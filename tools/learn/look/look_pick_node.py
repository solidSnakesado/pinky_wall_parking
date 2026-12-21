r"""tools/learn/look/look_pick_node.py - 시뮬 가운데 주행의 줄 고르기를 학습 모델이 함

역할: 사용자 12-18 승인 (2 단계 = 주행 연결, 시뮬 먼저). lot_sim 을 brain:=true 로 띄우면 주행 노드
      (lot_brain) 는 줄 고르기를 이 노드에 맡긴다. 이 노드는 학습 도구 파이썬 (venv, torch) 에서 돈다.
      - 차로 시작 = 주행 기록 brain_lane (지도 자세 + odom). 그 뒤 = 그 자세 + odom 으로 움직인 만큼
        (영상·스캔은 찍힌 시각의 odom). 차로 좌표 = look_lane.lane_frame (ENTER 위, TO_EXIT 아래)
      - 그림 = look_bag 과 같은 Floor (밝기 + 라이다), 차로 시작에서 처음부터 쌓음 (학습과 같음)
      - 차로를 STEP (look.yaml drive.step) 더 갈 때마다, 모델 후진이 끝날 때 (brain_resume) 묻고
        look_pick/action 에 보냄: {'lane', 'x', 'a' (0 직 1 왼 2 오 3 후), 'p' (확률), 't'}
      - 모델이 고른 줄로 간 동안은 안 묻고 그림만 쌓음 (기억), 그 줄 끝 (brain_row_end) 에서 자세를 다시 맞추고
        바로 물음 (vec 의 쪽별 간 횟수 + 1). 후진 중, 차로를 떠난 뒤 (U 턴 등) 에는 안 물음. 단 U 턴 마지막 구간
        (brain_turn, 12-19) = 아래 차로 그림을 그 자리에서 시작하고 바로 한 번 물음. 묶음은 회차마다
        시뮬을 다시 띄움 -> odom 시각이 거꾸로 가면 기록을 비우고 다음 brain_lane 을 기다림
      - 선택에 'seen' = 쪽마다 그림에 든 지도 줄 선 칸 수·밝기 (look_seen, 인식 확인용 기록)
      - vec = [옆, 왼·오 간 횟수 / 3, 간 거리, 가장 멀리 간 자리에서 물러난 거리, 후진 합] (look_env 와 같은 뜻)
- 구독 : camera/image_raw (실물 --robot = 핑키 압축 .../compressed), scan, odom,
  lot_drive/debug, tf  - 발행 : look_pick/action (JSON). 라이다 yaw 보정 = 시뮬 0, 실물 ROBOTS
- 실물 (12-21): --robot pinky1 = 실제 시계, 압축 영상, 카메라 파일·라이다 보정은 lot_real 과 같은 표
  (look_ros.robot), lot_real center:=true brain:=true 와 같은 도메인에서 제어 PC 가 띄움
실행: [WSL PC] 묶음 (cases/lot_center_model.sh) 과 같은 DOMAIN 의 둘째 터미널에서 먼저 띄움:
      source /opt/ros/jazzy/setup.bash && source install/setup.bash && \
      ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST PYTHONNOUSERSITE=1 \
        ~/venv/pinky_learn/bin/python tools/learn/look/look_pick_node.py <모델.zip>
      [메인 PC 실물] 같은 꼴에 --robot pinky1 (ROS_DOMAIN_ID·망은 lot_real 터미널과 같게)
      --lot 지도 (v28), --camera '' (시뮬), --upper / --lower preset,
      --save 폴더 = 물음마다 <차로>_<시각>.npz. 차로 길이 = preset 과 지도 줄 끝 (row_end) 중
      긴 쪽 (12-18 try3: 아래 P 끝 1.47 > 1.45 -> 줄 끝 영상 버려 답 없음)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import argparse  # 인자
import json  # 기록, 선택
import os  # 저장 폴더
from collections import deque  # odom 기록

# --- ROS 2, 외부 라이브러리 -------------------------------------------------------
import numpy as np  # 배열
import rclpy  # ROS 2
from look_ask import LaneAsk  # 그림 쌓기, 물을 때
from look_bag import choose, gray, points  # 모델 선택, 영상, 스캔 점
from look_ros import mount, pixels, robot, stamp  # 메시지 풀기, 라이다 tf, 로봇 값
from look_scene import load_cfg  # 설정
from look_seen import seen  # 줄 선 (인식 기록)
from look_view import View  # 카메라 시야
from nav_msgs.msg import Odometry  # odom
from pinky_wall_parking_maneuver.pose_math import compose, pose_at, relative, yaw_of
from rclpy.node import Node  # 노드
from rclpy.parameter import Parameter  # 시뮬 시각
from rclpy.qos import qos_profile_sensor_data  # 센서 QoS
from sensor_msgs.msg import CompressedImage, Image, LaserScan  # 카메라, 라이다
from std_msgs.msg import String  # 기록, 선택
from tf2_ros import Buffer, TransformListener  # 라이다 tf

KEEP = 600  # odom 기록 수 (30 Hz 로 20 s)


class LookPick(Node):
    """Ask the learned model which row side to approach, every STEP of lane."""

    def __init__(self, arg):
        super().__init__(
            'look_pick',
            parameter_overrides=[  # 실물 = 실제 시계 (영상·스캔·odom 은 모두 핑키 시각)
                Parameter('use_sim_time', Parameter.Type.BOOL, not arg.robot)
            ],
        )
        from stable_baselines3 import PPO  # 무거워 여기서

        cfg = load_cfg()
        self.model = PPO.load(arg.model, device='cpu')
        self.view, self.arg = View(arg.camera, cfg['grid']), arg
        presets = {'ENTER': arg.upper, 'TO_EXIT': arg.lower}
        self.ask = LaneAsk(cfg, self.view, arg.lot, presets)
        self.hist, self.odom = deque(maxlen=KEEP), None
        self.anchor = self.lidar = None  # 차로 자세의 닻 (지도, odom), 라이다 자리
        self.buf = Buffer()
        self.tfl = TransformListener(self.buf, self)
        self.pub = self.create_publisher(String, 'look_pick/action', 10)
        self.create_subscription(String, 'lot_drive/debug', self.on_record, 50)
        self.create_subscription(Odometry, 'odom', self.on_odom, 50)
        sensor = qos_profile_sensor_data
        if arg.robot:  # 핑키 = 압축 영상 (lot_real_args.IMAGE_TOPIC)
            img = (CompressedImage, 'camera/image_raw/compressed')
        else:
            img = (Image, 'camera/image_raw')
        self.create_subscription(*img, self.on_image, sensor)
        self.create_subscription(LaserScan, 'scan', self.on_scan, sensor)
        self.get_logger().info(f'모델 {arg.model} 준비, 주행 기록 brain_lane 기다림')

    def on_odom(self, msg):
        t, p = stamp(msg), msg.pose.pose
        if self.hist and t < self.hist[-1][0]:  # 시뮬을 다시 띄움 (시각 처음부터): 비움
            self.hist.clear()
            self.ask.lane = None
        self.odom = (p.position.x, p.position.y, yaw_of(p.orientation))
        self.hist.append((t, *self.odom))

    def on_record(self, msg):
        r = json.loads(msg.data)
        if r['event'] in ('brain_lane', 'brain_row_end', 'brain_turn'):  # 자세 닻
            self.anchor = (r['map'], r['odom'])
        if r['event'] in (
            'brain_lane',
            'brain_turn',
        ):  # 차로 시작 (U 턴 자리): 그림 새로
            self.ask.start(r['state'])
            self.ask.record(r)  # brain_turn = 이 자리에서 바로 물음
            self.get_logger().info(f'차로 {r["state"]} 시작')
            return
        self.ask.record(r)

    def lane_pose(self, t):
        """Return the lane pose (x, y, angle) at time t (odom history), or None."""
        L = self.ask.lane
        if L is None or self.odom is None:
            return None
        odom = pose_at(self.hist, t, self.odom)
        known, was = self.anchor
        p = relative(L['frame'], compose(known, relative(was, odom)))
        return p[0], p[1], float(np.arctan2(np.sin(p[2]), np.cos(p[2])))

    def on_scan(self, msg):
        pose = self.lane_pose(stamp(msg))
        self.lidar = self.lidar or mount(self.buf, msg.header.frame_id, self.arg.yaw)
        if pose is None or self.lidar is None:
            return
        r = np.asarray(msg.ranges, float)
        scan = (0, 0, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max)
        self.ask.scan(points((*scan, r), self.lidar), pose)

    def on_image(self, msg):
        pose = self.lane_pose(stamp(msg))
        if pose is None:
            return
        pix, enc = pixels(msg)
        ob = self.ask.image(self.view.cam.rectify(gray(pix, enc)), pose)
        if ob is None:
            return
        L = self.ask.lane
        a, probs = choose(self.model, ob)
        t = self.get_clock().now().nanoseconds * 1e-9
        pick = {'lane': L['state'], 'x': round(pose[0], 3), 'a': a, 'p': probs, 't': t}
        pick['seen'] = seen(L['floor'], L['rows'])  # 쪽마다 본 줄 선 칸, 밝기
        self.pub.publish(String(data=json.dumps(pick)))
        if self.arg.save:  # 받은 그림·vec 그대로 (look_pick_cmp.py 로 견줌)
            name = f'{self.arg.save}/{L["state"]}_{t:07.2f}.npz'
            np.savez_compressed(name, **ob, a=a, p=probs, pose=pose)


def main():
    from look_scene import REPO  # 저장소 폴더

    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument(
        '--lot', default=f'{REPO}/src/pinky_wall_parking_sim/config/lot_v28_map.yaml'
    )
    ap.add_argument('--camera', default='')  # '' = 시뮬 (--robot = 로봇 카메라)
    ap.add_argument('--robot', default='')  # 실물 로봇 (ROBOTS 키), '' = 시뮬
    ap.add_argument('--upper', default='v28_upper')
    ap.add_argument('--lower', default='v28_lower')
    ap.add_argument('--save', default='')  # 물을 때마다 그림 저장할 폴더 (없으면 안 함)
    arg = ap.parse_args()
    arg.yaw = 0.0  # 라이다 yaw 보정 (시뮬 0 도)
    if arg.robot:  # 실물: 라이다 보정·카메라 파일 = lot_real 과 같은 표
        arg.yaw, cam = robot(REPO, arg.robot)
        arg.camera = arg.camera or cam
    if arg.save:  # 없으면 첫 저장에서 노드가 멈춤 (12-19 try8)
        os.makedirs(arg.save, exist_ok=True)
    rclpy.init()
    node = LookPick(arg)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
