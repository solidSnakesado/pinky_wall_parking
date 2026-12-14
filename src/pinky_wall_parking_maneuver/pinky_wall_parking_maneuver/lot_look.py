"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_look.py

달리면서 라이다로 칸 보기 (직각·평행 줄 모두)

역할: 출발 전에 서서 보는 RowLook (lot_rows) 은 로봇이 움직이면 본 것을 버린다. 입구 밖에서 출발하면 직각 칸이
      라이다 거리 (1.2 m) 밖이라, 차로를 달리는 동안에도 같은 격자 (odom 좌표) 에 스캔을 계속 쌓아 칸마다
      free / taken / unseen 을 낸다 (판정 규칙은 RowLook.state 그대로: 빛이 칸 입구 쪽 절반을 min_hits 장
      지나갔고 칸 안에 물체 격자가 없고, 칸 전체가 라이다 거리 안인 스캔이 min_hits 장이면 free).
      평행 줄 칸도 같은 규칙: 입구 = 차선 쪽 선, 안쪽 = 연석 쪽. ROS 미사용.
- 쓰는 곳: lot_center (차로 가운데 주행 중 줄 고르기), lot_guard (스캔 넣기)
- 한계: odom 밀림만큼 칸 자리가 어긋나 보임 (입구 화살표로 고친 뒤에는 작음), 라이다 높이보다 낮은 물체는 안 보임
실행: 라이브러리 (lot_center, lot_guard, test_lot_center)
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 벡터

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.lot_map import (
    normal_to_curb,  # 차선 -> 연석 쪽
    slot_center,  # 평행 칸 중심
    slot_size,  # 평행 칸 길이·폭
    travel,  # 진행 방향
)
from pinky_wall_parking_maneuver.lot_perp import perp_slot  # 직각 칸 중심·크기
from pinky_wall_parking_maneuver.lot_rows import RowLook  # 칸 판정 규칙


def slot_boxes(lot, name, yaw):
    """Return [(slot, (x, y, yaw, depth, width))] of row name in map coordinates: yaw
    = entrance -> inside, depth = entrance to back, width = along the row. yaw =
    heading of the drive (parallel rows: which way the lane is driven).
    """
    if name in lot.perp:
        row = lot.perp[name]
        return [(s, perp_slot(row, s)) for s in row.slots if s != '-']
    row = lot.rows[name]
    u = travel(row, yaw)
    n = normal_to_curb(row, u)
    length, depth = slot_size(row, u)
    inward = float(np.arctan2(n[1], n[0]))
    return [
        (s, (*slot_center(row, yaw, s)[:2], inward, depth, length)) for s in row.slots
    ]


class LaneLook(RowLook):
    """Lidar look at the slots kept while the robot drives (scans stay in odom)."""

    def still(self, robot):
        """Never start again: a moving robot keeps adding to the same odom grid."""
        return True

    def states(self, lot, name, to_odom, yaw):
        """Return {slot: 'free' | 'taken' | 'unseen'} of row name; to_odom = map pose
        -> odom pose (the map pose believed now), yaw = drive heading (map).
        """
        if self.at is None:
            return {s: 'unseen' for s, _ in slot_boxes(lot, name, yaw)}
        occ = self.view.occupied()
        return {
            s: self.state(occ, to_odom(b[:3]), b[3], b[4])
            for s, b in slot_boxes(lot, name, yaw)
        }
