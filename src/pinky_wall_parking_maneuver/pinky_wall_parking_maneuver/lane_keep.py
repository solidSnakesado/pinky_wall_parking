"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lane_keep.py - 탐색 주행을 차선 쪽 선에 맞추기 (선 기준 주행)

역할: 칸 탐색 중 카메라 선 지도의 차선 쪽 선과 나란히, 선에서 정한 옆 거리로 달리게 하는 회전 속도를 낸다. ROS 미사용.
방법: (차선 유지 주행: 선 검출 -> 선과의 옆 오차·방향 오차로 조향)
      - 선: slot_fusion.frame (칸을 찾을 때와 같은 차선 쪽 선. 진행 방향과 lane_deg 안, min_lane 이상, 가장 가까운 선).
        영상마다 (선 지도가 바뀔 때) 다시 고름. 못 고르면 마지막 선을 그대로 씀
      - 목표 옆 거리 offset = 차체 반폭 + 회전 때 모서리가 밖으로 나가는 양 + 장애물 여유 (ObsParams, CarParams, 로봇 값).
        모서리 = 최소 회전 반경 R 로 칸 반대쪽으로 꺾을 때 차체 앞·뒤 끝 모서리 (주차 첫 움직임이 그렇게 꺾음, 12-04 시뮬:
        65 mm 에서 뒷모서리가 칸 줄 띠에 들어감). 선에 가까울수록 앞 카메라가 칸 앞부분을 일찍 봄
      - 조향: 목표 방향 = 선 방향 + 옆 오차를 줄이는 각 atan (옆 오차 / R), 그 각은 lane_deg 의 절반 안 (lane_deg 를 넘어
        돌면 frame 이 그 선을 차선 쪽 선으로 안 고름. 한도 = lane_deg 이면 약 15 deg 까지 돌아 여유가 없고, 선 각도·자세
        오차가 더해져 선을 잃음, 12-04 시뮬 50 mm/s BC_A_r -> 절반 = 오차 여유). w = v x (방향 오차 / lookahead), |w| <= v / R
      - 선을 보기 전: 출발 방향 유지 (w = -k_yaw x 출발 기준 방향, 기존 탐색과 같음)
      자세는 모두 탐색 노드의 출발 기준 (선 지도와 같은 좌표)
실행: 라이브러리 (slot_search_node 에서 호출, test_lane_keep)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math                                                                         # 각도

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np                                                                  # 벡터

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.car_path import CarParams                          # 회전 반경, 점 간격
from pinky_wall_parking_maneuver.obstacles import ObsParams                         # 차체 반폭, 여유
from pinky_wall_parking_maneuver.slot_fusion import frame                           # 차선 쪽 선 고르기
from pinky_wall_parking_maneuver.slot_fusion import FusionParams                    # 차선 쪽 선 조건


class LaneKeep:
    """Turn rate for the search drive: parallel to the lane-side line at offset on the robot side."""

    def __init__(self, v, k_yaw, fp=None, op=None, cp=None):
        op, cp      = op or ObsParams(), cp or CarParams()
        self.fp     = fp or FusionParams()
        self.v      = v                                                             # 탐색 속도 (m/s)
        self.k_yaw  = k_yaw                                                         # 선을 보기 전 방향 유지 이득
        r = cp.turn_radius + op.body_w                                              # 회전 바깥 옆면 반경
        swing = math.hypot(r, max(-op.body_x[0], op.body_x[1])) - r                 # 모서리가 옆면보다 나가는 양
        self.offset = op.body_w + swing + op.margin                                 # 선 중심 -> 로봇 중심 목표 (m)
        self.cp     = cp                                                            # 회전 반경 R, 앞보기
        self.max_a  = math.radians(self.fp.lane_deg) / 2                            # 선과의 각도 한도 (절반 = 오차 여유)
        self.line   = None                                                          # (선 방향 rad, 칸 쪽 법선, 목표 t)
        self.seen   = None                                                          # 처음 본 로봇 -> 선 거리 (m)

    def update(self, lines, pose):
        """Update the lane-side line from map lines seen with the robot at pose; return True on the first line."""
        fr = frame(lines, pose, self.fp)
        if fr is None:
            return False
        e, n, t0, _ = fr                                                            # 선 방향, 칸 쪽 법선, 선 위치
        first = self.line is None
        self.line = (math.atan2(e[1], e[0]), n, t0 - self.offset)                   # 목표 = 선에서 로봇 쪽 offset
        self.seen = self.seen if self.seen is not None else t0 - float(n @ np.array(pose[:2]))
        return first

    def turn(self, pose):
        """Return the turn rate w (rad/s) at pose (start frame)."""
        if self.line is None:                                                       # 선 전: 출발 방향 유지
            return -self.k_yaw * math.remainder(pose[2], 2 * math.pi)
        yaw, n, t = self.line
        d    = float(n @ np.array(pose[:2])) - t                                    # 목표보다 선 쪽 (+) 거리
        side = n[0] * -math.sin(yaw) + n[1] * math.cos(yaw)                         # 칸 쪽 = 선 방향 왼쪽 (+1) / 오른쪽 (-1)
        a    = max(-self.max_a, min(self.max_a, math.atan2(d, self.cp.turn_radius)))  # 선에 다가가는 / 멀어지는 각
        err  = math.remainder(yaw - side * a - pose[2], 2 * math.pi)                # 목표 방향 - 지금 방향
        kmax = 1.0 / self.cp.turn_radius
        return self.v * max(-kmax, min(kmax, err / self.cp.lookahead))              # 차량 조건 |w| <= v / R

    def text(self, pose):
        """Return a log text: first seen distance to the line (mm), line angle to the heading (deg), target (mm)."""
        rel = math.degrees(math.remainder(self.line[0] - pose[2], 2 * math.pi))
        return f"lane keep: line {self.seen * 1000:.1f} mm, {rel:+.1f} deg, target {self.offset * 1000:.0f} mm"
