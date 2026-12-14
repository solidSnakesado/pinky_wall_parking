"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_reach.py

차로 가운데 (또는 U 턴 끝) 에서 칸 줄의 탐색에 칸보다 먼저 닿는지 경로로 계산

역할: LotCenter (lot_center.py) 와 LotLower (lot_lower.py) 가 쓰는 계산 (lot_center.py 에서 나눔,
      파일 200 줄 규칙). 새 숫자 없음: 닿음 = 전진만 경로 (lot_route.forward, CarParams 회전 반경)
      가 있음. ROS 미사용.
      - 직각 = 탐색 선 위의 칸 앞 선 자리까지 전진 경로, 평행 = 탐색 시작 (첫 나눔 선 앞) 까지 전진 경로
      - join_search: 가운데에서 고른 직각 줄의 탐색 선에 올라서는 경로 (올라선 자세를 탐색 기준으로 남김).
        lot_seen.search_path 와 같은 고리지만 그 함수는 탐색 선 끝까지 이은 경로를 돌려줘 start_search 의
        join 인자로 못 씀 (lot_seen 은 메인 PC 브랜치 파일이라 고치지 않음)
실행: 라이브러리 (lot_center, lot_lower, test_lot_center, test_lot_lower)
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 벡터

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.lot_look import slot_boxes  # 칸 자리
from pinky_wall_parking_maneuver.lot_map import search_start  # 평행 탐색 시작
from pinky_wall_parking_maneuver.lot_perp import search_line  # 직각 탐색 길
from pinky_wall_parking_maneuver.lot_route import (
    at_speed,  # 탐색 속도
    forward,  # 전진만 경로
)


class LotReach:
    """Reach checks of the lane-center drives (mixin of LotDrive)."""

    def reach(self, name, slot, odom):
        """Return how far ahead (m) slot of row name starts if its row search can be
        reached forward from odom before it, else None (self.yaw = lane heading).
        """
        box = dict(slot_boxes(self.lot, name, self.yaw))[slot]
        u = np.array([np.cos(self.yaw), np.sin(self.yaw)])
        pose = self.to_map(odom)
        ahead = float(u @ (np.array(box[:2]) - pose[:2])) - box[4] / 2  # 칸 앞 선
        if name in self.lot.perp:
            end = search_line(self.lot, self.lot.perp[name], self.offset)[1]
            q = np.array(end[:2]) + u * (
                ahead - float(u @ (np.array(end[:2]) - pose[:2]))
            )
            goal = (float(q[0]), float(q[1]), end[2])
        else:  # 평행: 탐색 시작 (첫 나눔 선 앞, 가장 짧은 lead)
            goal = search_start(
                self.lot.rows[name], self.yaw, self.offset, self.cp.step
            )
        if ahead <= 0 or not forward(odom, self.to_odom(goal), self.cp):
            return None
        return ahead

    def unsettled(self, looks):
        """Return the (row, slot) still to be looked at: not taken, not passed."""
        return [
            (n, s)
            for n, states in looks.items()
            for s, st in states.items()
            if st != 'taken' and (n, s) not in self.passed
        ]

    def join_search(self, odom):
        """Return (gears, map pose) onto the row search line at the nearest point
        reachable forward (the join pose = search frame, see the file header).
        """
        end = self.line[1]
        u = np.array([np.cos(end[2]), np.sin(end[2])])
        back = float(u @ (np.array(end[:2]) - self.to_map(odom)[:2]))
        slow = at_speed(self.cp, self.cruise)
        for k in np.arange(back, 0.0, -self.cp.step):
            p = np.array(end[:2]) - u * k
            goal = (float(p[0]), float(p[1]), end[2])
            if gears := forward(odom, self.to_odom(goal), slow):
                return gears, goal
        return None, end
