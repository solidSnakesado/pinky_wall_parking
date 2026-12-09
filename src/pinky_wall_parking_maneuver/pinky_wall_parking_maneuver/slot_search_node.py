"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/slot_search_node.py - 칸 위치 모르는 상태에서 평행 칸 찾기 (ROS 2 노드)

역할: 차선을 따라 저속 직진하며 카메라 칸 선 지도 (line_map) 와 라이다 앞뒤 차 (원통) 를 쌓고, 빈 칸을 확정하면 정지해서
      주차 노드 (slot_parallel_node) 에 넘긴다. 계산은 search_core.SearchCore (bag 도구 search_eval 과 공용), 여기는 ROS 입출력.
- 구독 : 영상 (image_topic, compressed = true 면 CompressedImage, reliable depth 1), odom, scan, tf
- 발행 : cmd_vel, slot_search/state (String), slot_search/debug (String JSON, 영상 처리마다 + 상태 바뀔 때 판단 근거,
         search_record 참고. 학습 데이터용으로 bag 에 녹화), 칸 넘기기 = slot_goal.GoalSender (slot_parallel/goal + goal_size (잰 칸
         길이·폭) + goal_cars (탐색 중 본 이웃 차) + goal_occ (칸 둘레 물체 격자, 모양 무관), 같은 header). 서비스: slot_search/start
방법: CRUISE: cruise_v 전진, 조향 = lane_keep (선 기준 주행, 선을 보기 전에는 출발 방향 유지), 영상은 image_period 마다 한 장
        - 자세: 출발 기준 (출발 = 원점, 진행 = +x. 실물 odom 은 누적되어 그대로 쓰면 선 지도 범위 밖), goal 만 odom.
          영상·스캔은 찍힌 시각 (header stamp) 의 odom (기록 약 20 s 보간): 영상이 늦게 오면 구분선이 지도에서 흩어짐
        - 스캔 -> SearchCore.scan (guard_gap 안에 물체면 바로 정지 + FAIL), 영상 -> SearchCore.image (확정이면 STOP)
      STOP: 정지, settle 초 (기본 0 = 바로) 뒤 confirm_k 개 평균을 goal 로 -> DONE. 줄 끝 / 차선 놓침 / max_dist 면 정지 + FAIL
      파라미터: 노드 것 (NODE) + 탐색 판단 (search_core.DEFAULTS: need, confirm_k, pick, guard_gap, lane_lost 등).
      slot_side 는 주차 노드와 같아야 함. slot_length / slot_width = 표준 칸 길이·폭 (선 가운데 간격, 기본 = FusionParams).
      min_scans = 영상 전 스캔 수.
      size_free = true 면 표준 칸 크기 없이 카메라로 잰 네 변만으로 칸을 찾음 (fusion_params.FusionParams 하한·상한)
실행: ros2 run pinky_wall_parking_maneuver slot_search_node 뒤 ros2 service call /slot_search/start std_srvs/srv/Trigger
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
from collections import deque                                                       # odom 기록
import math                                                                         # 각도

# --- ROS 2, 외부 라이브러리 -------------------------------------------------------
from cv_bridge import CvBridge                                                      # 영상 변환
from geometry_msgs.msg import Twist                                                 # 속도 명령
from nav_msgs.msg import Odometry                                                   # odom
from pinky_wall_parking_perception.line_extraction import REAL_NEAR                 # 실물 근거리 보정표
from rclpy.node import Node                                                         # 노드 기본 클래스
from rclpy.qos import qos_profile_sensor_data                                       # 센서 QoS
from rclpy.qos import QoSProfile                                                    # 영상 QoS
from rclpy.qos import ReliabilityPolicy                                             # 영상 QoS
from sensor_msgs.msg import CompressedImage                                         # 압축 영상
from sensor_msgs.msg import Image                                                   # 원본 영상
from sensor_msgs.msg import LaserScan                                               # 라이다
from std_msgs.msg import String                                                     # 상태
from std_srvs.srv import Trigger                                                    # 시작
from tf2_ros import Buffer                                                          # tf 버퍼
from tf2_ros import TransformListener                                               # tf 수신

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.fusion_params import FusionParams                  # 칸 규격
from pinky_wall_parking_maneuver.obstacles import ObsParams                         # 원통·차체 파라미터
from pinky_wall_parking_maneuver.pose_math import compose                           # 자세 곱
from pinky_wall_parking_maneuver.pose_math import pose_at                           # 찍힌 시각의 odom
from pinky_wall_parking_maneuver.pose_math import relative                          # 출발 기준 자세
from pinky_wall_parking_maneuver.pose_math import scan_points                       # 스캔 -> 점
from pinky_wall_parking_maneuver.pose_math import stamp                             # 메시지 시각
from pinky_wall_parking_maneuver.pose_math import yaw_of                            # 쿼터니언 -> yaw
from pinky_wall_parking_maneuver.ros_helpers import lidar_mount                     # 라이다 장착 자세
from pinky_wall_parking_maneuver.ros_helpers import run                             # 노드 실행 (Ctrl+C 처리)
from pinky_wall_parking_maneuver.ros_helpers import to_rgb                          # 영상 -> rgb
from pinky_wall_parking_maneuver.ros_helpers import twist                           # 속도 메시지
from pinky_wall_parking_maneuver.search_core import DEFAULTS                        # 탐색 판단 파라미터
from pinky_wall_parking_maneuver.search_core import SearchCore                      # 탐색 계산
from pinky_wall_parking_maneuver.search_record import record                        # 판단 근거 기록
from pinky_wall_parking_maneuver.search_record import to_json                       # 기록 -> JSON
from pinky_wall_parking_maneuver.slot_goal import GoalSender                        # 주차 노드로 넘기기

NODE = (("image_topic", "camera/image_raw"), ("compressed", False), ("image_period", 0.2), ("max_dist", 0.6),
        ("settle", 0.0), ("min_scans", 3), ("laser_yaw_offset_deg", 0.0), ("near_correction", False),
        ("slot_length", FusionParams.length), ("slot_width", FusionParams.width), ("size_free", False))  # + DEFAULTS


class SlotSearchNode(Node):

    def __init__(self):
        super().__init__("slot_search")
        self.p = p = {n: self.declare_parameter(n, v).value for n, v in NODE + tuple(DEFAULTS.items())}
        self.op, self.bridge = ObsParams(), CvBridge()
        self.fp = FusionParams(length=p["slot_length"], width=p["slot_width"], size_free=bool(p["size_free"]))  # 칸 규격
        self.phase, self.odom, self.lidar, self.start = "IDLE", None, None, None    # 상태, odom, 라이다 tf, 출발
        self.core, self.img_t, self.hist = None, -1e9, deque(maxlen=600)            # 탐색 계산, 영상 시각, odom 기록
        self.buf = Buffer()                                                         # tf (라이다 장착 위치)
        self.tfl = TransformListener(self.buf, self)
        self.cmd_pub   = self.create_publisher(Twist, "cmd_vel", 10)
        self.sender    = GoalSender(self)                                           # 칸 goal + 잰 크기 + 이웃 차
        self.state_pub = self.create_publisher(String, "slot_search/state", 10)
        self.dbg_pub   = self.create_publisher(String, "slot_search/debug", 50)        # 판단 근거 (학습 데이터)
        self.cmd = (0.0, 0.0)                                                       # 마지막 속도
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(CompressedImage if p["compressed"] else Image, p["image_topic"], self.on_image,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))  # best-effort 는 거의 잃음
        self.create_service(Trigger, "slot_search/start", self.on_start)
        self.create_timer(0.05, self.on_timer)                                      # 20 Hz
        self.get_logger().info(f"slot_search ready: image {p['image_topic']} (compressed {p['compressed']}), cruise "
                               f"{p['cruise_v']} m/s, max {p['max_dist']} m, need {p['need']}, "
                               f"confirm {p['confirm_k']} x {p['confirm_tol'] * 1000:.0f} mm, "
                               f"size {'measured only' if p['size_free'] else 'standard'}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def set_phase(self, phase, **extra):
        self.phase = phase
        self.state_pub.publish(String(data=phase))
        self.get_logger().info(f"slot search {phase}")
        self.publish_record(phase, **extra)

    def publish_record(self, event, img=None, lines=(), **extra):
        """Publish the current search record (search_record.record) on slot_search/debug."""
        c = self.core
        if self.odom is None or self.start is None or c is None:
            return
        rec = record(self.now(), event, self.phase, relative(self.start, self.odom), self.cmd, img=img, lines=lines,
                     cars=c.track.pucks(), occ=len(c.track.occupied()), fp=self.fp, end=c.end, **{**c.last, **extra})
        self.dbg_pub.publish(String(data=to_json(rec)))

    def on_odom(self, msg):
        self.odom = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_of(msg.pose.pose.orientation))
        self.hist.append((stamp(msg), *self.odom))                                  # 약 20 s (30 Hz)

    def on_start(self, request, response):
        if self.odom is None or self.phase == "CRUISE":
            response.success, response.message = False, f"busy or no odom ({self.phase})"
            return response
        self.start, self.core = self.odom, SearchCore(self.p, self.fp, self.op)     # 새 탐색 (출발 = 지금 odom)
        self.get_logger().info(f"lines seen up to {self.core.map.lp.far:.3f} m ahead, "
                               f"slot dividers only from within {self.core.map.sure:.3f} m")
        self.set_phase("CRUISE")
        response.success, response.message = True, "started"
        return response

    def fail(self, reason):
        self.cmd, self.core.end = (0.0, 0.0), reason                                # 바로 멈춤
        self.cmd_pub.publish(twist(0.0, 0.0))
        self.get_logger().info(reason)
        self.set_phase("FAIL")

    def on_scan(self, msg):
        if self.odom is None or self.phase != "CRUISE":
            return
        self.lidar = self.lidar or lidar_mount(self.buf, msg.header.frame_id, self.p["laser_yaw_offset_deg"])
        if self.lidar is None:
            return
        robot = relative(self.start, pose_at(self.hist, stamp(msg), self.odom))     # 스캔 시각 자세 (출발 기준)
        sensor = compose(robot, self.lidar)
        pts = scan_points(msg, sensor, REAL_NEAR if self.p["near_correction"] else None)
        if hit := self.core.scan(pts, robot, sensor[:2]):                           # 차체 앞 / 칸 쪽 옆 guard_gap 안에 물체
            self.fail(hit)

    def on_image(self, msg):
        c = self.core
        if (self.phase != "CRUISE" or self.odom is None or c.scans < self.p["min_scans"]
                or self.now() - self.img_t < self.p["image_period"]):
            return
        self.img_t, odom = self.now(), relative(self.start, pose_at(self.hist, stamp(msg), self.odom))
        if (rgb := to_rgb(self.bridge, msg, self.p["compressed"], self.get_logger())) is None:
            return
        done = c.image(rgb, odom, self.now())                                       # 선 지도, 차선, 후보, 확정, 줄 끝
        for text in c.log:
            self.get_logger().info(text)
        if done:
            self.stop_t = self.now()
            self.set_phase("STOP")
        self.publish_record("image", img=stamp(msg), lines=c.lines)                 # 이 영상의 판단 근거

    def on_timer(self):
        if self.phase == "CRUISE":
            far = math.hypot(self.odom[0] - self.start[0], self.odom[1] - self.start[1]) > self.p["max_dist"]
            if self.core.end or far:                                                # 줄 끝 / 차선 놓침 / 너무 멀리 감
                return self.fail(self.core.end or f"max_dist {self.p['max_dist']} m: no slot confirmed")
            w = self.core.keep.turn(relative(self.start, self.odom))                # 선 기준 (선 전: 이웃 줄 / 칸 쪽 기울기)
            self.cmd = (self.p["cruise_v"], w)
            self.cmd_pub.publish(twist(*self.cmd))
        elif self.phase == "STOP":
            self.cmd = (0.0, 0.0)
            self.cmd_pub.publish(twist(0.0, 0.0))
            if self.now() - self.stop_t >= self.p["settle"]:                        # 바로 넘김 (멈춤 대기는 주차 노드 settle)
                self.handoff()

    def handoff(self):
        (rx, ry, ryaw), size, cars, occ = self.core.goal()                          # 출발 기준: 칸, 잰 크기, 이웃 차, 물체 격자
        cx, cy, yaw = compose(self.start, (rx, ry, ryaw))                           # 출발 기준 -> odom
        cars = [compose(self.start, (*c, 0.0))[:2] for c in cars]
        occ = [compose(self.start, (*q, 0.0))[:2] for q in occ]
        self.sender.send((cx, cy, yaw), size, cars, self.get_clock().now().to_msg(), occ)
        h = self.core.hits
        self.get_logger().info(f"goal slot ({cx:.3f}, {cy:.3f}, {math.degrees(yaw):.1f} deg, side {h[-1].side}), "
                               f"from start ({rx:.3f}, {ry:.3f}), length {size[0]:.3f}, "
                               f"width {size[1]:.3f}, cars {len(cars)}, occ {len(occ)}, {h[-1].src}")
        self.set_phase("DONE", goal={"start": [round(rx, 4), round(ry, 4)], "odom": [round(cx, 4),
                       round(cy, 4), round(yaw, 4)], "length": round(size[0], 4), "width": round(size[1], 4)})


def main(args=None):
    run(SlotSearchNode, args)
