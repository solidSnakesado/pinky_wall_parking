"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_guard.py

지도 길 앞 감시 (라이다)

역할: lot_drive_node 의 LotDriveNode 가 상속 (파일 200 줄 규칙으로 나눔). 줄 선택 룰 (rows) 이면 출발 전
      (IDLE) 스캔을 RowLook 에 모아 직각 칸이 비었는지 미리 봄 (look_free). 차로 가운데 주행 (center) 이면
      LaneLook 에 지도 길을 달리는 동안 (ENTER, UTURN, TO_EXIT) 에도 쌓음 (look_states,
      lot_center, lot_lower). brain 이면 look_pick/action (모델 선택, JSON) 을 받아 LotBrain 에 넘김.
      이 노드가 지도 길 (ENTER, UTURN, TO_EXIT) 을 달리는 동안 스캔을 찍힌 시각 자세로 점으로 바꿔,
      차체 앞 guard_gap 안에 물체가 있으면
      LotDrive.block(글) (멈춰 기다림), 없으면 block(None) (다시 감). 돌 때는 지금 명령 (self.cmd) 의
      원호로 간 차체 자리도 봄 (guard_swept.swept_hit).
      스캔 찍힌 시각 (scan_t) 은 lot_stale 이 씀 (오래된 스캔이면 멈춤). 뒤로 곧게 갈 때 (모델 후진) 는 원호가
      직선이라 swept_hit 이 차체 뒤 guard_gap 자리를 봄 = 뒤 감시. back_room = 모델 후진 한도 (lot_brain):
      마지막 스캔에서 뒤 감시가 멈추기 전까지 곧게 갈 수 있는 거리 (free_geom.clear 를 뒤로).
      탐색 노드의 앞 감시 (search_core.scan -> search_guard.guard_hit) 와 같은 함수·값: guard_gap
      (search_params), 앞 구역 폭 = 차체 반폭 + 장애물 여유 (ObsParams.margin). 칸 쪽 옆 감시는 없음
      (side 0, 지도 길은 칸 밖).
- 구독 : scan (LaserScan), tf (라이다 장착 위치), look_pick/action (String, brain 일 때)
- 파라미터: laser_yaw_offset_deg, near_correction (탐색 노드와 같은 값, launch 가 넘김), guard_gap
  (0 = 끔), brain, brain_back, brain_step
실행: 라이브러리 (lot_drive_node)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import json  # 모델 선택 (look_pick/action)
from collections import deque  # odom 기록

# --- ROS 2, 외부 라이브러리 -------------------------------------------------------
import numpy as np  # 방향
from pinky_wall_parking_perception.line_extraction import (
    REAL_NEAR,  # 실물 근거리 보정표
)
from rclpy.qos import qos_profile_sensor_data  # 센서 QoS
from sensor_msgs.msg import LaserScan  # 라이다
from std_msgs.msg import String  # 모델 선택 (lot_brain)
from tf2_ros import (
    Buffer,  # tf 버퍼
    TransformListener,  # tf 수신
)

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.free_geom import clear  # 곧게 갈 수 있는 거리
from pinky_wall_parking_maneuver.guard_swept import swept_hit  # 도는 동안 차체 자리
from pinky_wall_parking_maneuver.lot_base import DRIVES  # 지도 길 상태
from pinky_wall_parking_maneuver.lot_brain import ASK_STEP  # 판단 한 걸음
from pinky_wall_parking_maneuver.lot_brain_look import sweep_r  # 제자리 돌기 원
from pinky_wall_parking_maneuver.lot_look import LaneLook, RowLook  # 칸 보기
from pinky_wall_parking_maneuver.lot_rows import plan_rows  # 줄 순서 검사
from pinky_wall_parking_maneuver.obstacles import ObsParams  # 차체 크기, 여유
from pinky_wall_parking_maneuver.pose_math import (
    compose,  # 자세 곱
    pose_at,  # 찍힌 시각의 odom
    scan_points,  # 스캔 -> 점
    stamp,  # 메시지 시각
)
from pinky_wall_parking_maneuver.ros_helpers import lidar_mount  # 라이다 장착 자세
from pinky_wall_parking_maneuver.search_guard import guard_hit  # 앞 물체 판정
from pinky_wall_parking_maneuver.search_params import DEFAULTS  # guard_gap 기본값

LOOKS = ('ENTER', 'UTURN', 'TO_EXIT')  # 달리며 칸을 보는 지도 길 상태

GUARD = (
    ('laser_yaw_offset_deg', 0.0),
    ('near_correction', False),
    ('guard_gap', DEFAULTS['guard_gap']),
    (
        'lead_min',
        0.0,
    ),  # 평행 탐색 시작 최소 앞 거리 (lot_center, 실물 launch = 카메라 믿을 거리)
    ('brain', False),  # true = 줄 고르기를 학습 모델이 함 (lot_brain)
    (
        'lead_near',
        0.0,
    ),  # 곧바로 붙을 때 칸 앞 선까지 최소 (lot_reach, 카메라 바닥 그림 시작)
    ('brain_back', 0.8),  # 모델 그림 뒤쪽 폭 (m, look.yaml grid.window.back): 후진할 칸
    ('brain_step', ASK_STEP),  # 판단 한 걸음 (m, look.yaml drive.step): 후진 끝 여유
)


class LotGuard:
    """Front lidar guard of the map drives (mixin for LotDriveNode, uses its odom,
    drive and flush).
    """

    def setup_guard(self, center=False):
        """Set up the guard; center = keep looking at the slots while driving."""
        self.g = {n: self.declare_parameter(n, v).value for n, v in GUARD}
        self.op, self.lidar = ObsParams(), None
        kind = LaneLook if center else RowLook
        if self.drive.plan:  # 줄 순서: 가운데 주행이 아니면 U 턴 뒤 줄은 하나만
            plan_rows(self.drive.lot, sum(self.drive.plan, []), center)
        self.look = kind(self.op) if self.drive.plan else None  # 줄 선택 룰
        if center and self.look:
            self.drive.use_center(
                self.look_states, self.look.view.cell, self.g['lead_min']
            )
            if self.g['brain']:  # 모델 선택 받기 (lot_brain)
                self.drive.use_brain(
                    self.g['brain_back'],
                    self.back_room,
                    self.g['lead_near'],
                    self.spin_room,
                    self.g['brain_step'],
                )
                self.create_subscription(String, 'look_pick/action', self.on_pick, 10)
        self.cmd, self.scan_t = (0.0, 0.0), None  # 지금 명령, 마지막 스캔 찍힌 시각
        self.far = 0.0  # 라이다 최대 거리 (뒤쪽에 점이 없을 때 후진 한도)
        self.hist = deque(maxlen=600)  # odom 기록 약 20 s (30 Hz), on_odom 이 채움
        self.buf = Buffer()  # tf (라이다 장착 위치)
        self.tfl = TransformListener(self.buf, self)
        self.create_subscription(
            LaserScan, 'scan', self.on_scan, qos_profile_sensor_data
        )

    def on_pick(self, msg):
        self.drive.brain_in(json.loads(msg.data))

    def on_scan(self, msg):
        self.scan_t, self.far = stamp(msg), float(msg.range_max)
        moving = isinstance(self.look, LaneLook) and self.drive.state in LOOKS
        look = self.look if self.drive.state == 'IDLE' or moving else None  # 칸 보기
        if self.odom is None or not (look or self.drive.state in DRIVES):
            return
        self.lidar = self.lidar or lidar_mount(
            self.buf, msg.header.frame_id, self.g['laser_yaw_offset_deg']
        )
        if self.lidar is None or not (look or self.g['guard_gap'] > 0):
            return
        robot = pose_at(self.hist, stamp(msg), self.odom)  # 스캔 시각 자세
        near = REAL_NEAR if self.g['near_correction'] else None
        sensor = compose(robot, self.lidar)
        pts = scan_points(msg, sensor, near)
        self.drive.points = pts  # 화살표 한 바퀴의 빈 거리·꺾는 길 검사 (lot_free)
        if look:
            look.update(pts, robot, sensor[:2], msg.angle_increment)
        if self.drive.state not in DRIVES or not self.g['guard_gap'] > 0:
            return
        gap, wide = self.g['guard_gap'], self.op.margin
        hit = guard_hit(pts, robot, self.op, 0, gap, side_gap=wide) or swept_hit(
            pts, robot, self.op, *self.cmd, gap
        )
        self.drive.block(hit)
        self.flush()

    def back_room(self, odom):
        """How far the robot can back straight from odom (m) in the last scan before
        the rear guard would stop it (lot_brain); the lidar range if nothing is behind.
        """
        if self.drive.points is None:
            return 0.0
        back = -np.array([np.cos(odom[2]), np.sin(odom[2])])
        room = clear(
            self.drive.points, np.asarray(odom[:2]), back, self.op, -self.op.body_x[0]
        )
        return max(0.0, min(room, self.far) - self.g['guard_gap'])

    def spin_room(self, odom):
        """Room (m) between the circle the body corners sweep turning in place at odom
        and the nearest point of the last scan, less guard_gap (lot_brain_look).
        """
        if self.drive.points is None:
            return 0.0
        d = np.hypot(*(np.asarray(self.drive.points)[:, :2] - odom[:2]).T)
        near = float(d.min()) if len(d) else self.far
        return near - sweep_r(self.op) - self.g['guard_gap']

    def look_free(self, name):
        """Free slot names of perpendicular row name in the start look (lot_rows)."""
        row = self.drive.lot.perp[name]
        return self.look.free(row, self.drive.to_odom, self.odom)

    def look_states(self, name, yaw):
        """Slot states of row name seen so far while driving (lot_look.LaneLook)."""
        return self.look.states(self.drive.lot, name, self.drive.to_odom, yaw)
