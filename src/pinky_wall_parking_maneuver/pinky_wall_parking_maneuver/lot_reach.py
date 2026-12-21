"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_reach.py

차로 가운데 (또는 U 턴 끝) 에서 칸 줄의 탐색에 칸보다 먼저 닿는지 경로로 계산

역할: LotCenter (lot_center.py) 와 LotLower (lot_lower.py) 가 쓰는 계산 (lot_center.py 에서 나눔,
      파일 200 줄 규칙). 새 숫자 없음: 닿음 = 전진만 경로 (lot_route.forward, CarParams 회전 반경)
      가 있음. ROS 미사용.
      - 닿음 = 그 칸 앞 선 (나눔 선) 보다 lead_min (카메라 믿을 거리: 그 선이 믿는 시야 밖에서 들어오며
        보임) 앞의 탐색 선 자리까지 전진 경로 (직각 = 탐색 선 위, 평행 = 그 칸 앞 나눔 선 앞의 탐색 시작).
        12-15: 평행을 첫 나눔 선 앞으로만 하면 세 칸 모두 x 1.42 에서 정해져 먼 칸 C 는 라이다 거리 밖
      - join_search: 가운데에서 고른 직각 줄의 탐색 선에 올라서는 경로 (올라선 자세를 탐색 기준으로 남김).
        lot_seen.search_path 와 같은 고리지만 그 함수는 탐색 선 끝까지 이은 경로를 돌려줘 start_search 의
        join 인자로 못 씀 (lot_seen 은 메인 PC 브랜치 파일이라 고치지 않음)
      - join_reach: 모델이 줄을 고를 때 (lot_brain) 의 닿음 = 그 줄 탐색 선에 곧바로 붙는 자리 (center_pick 이
        실제로 가는 길: 직각 join_on, 평행 lane_change) 가 그 칸 앞 선보다 앞. lead_min 없음 (사용자 12-19 승인:
        U 턴 바로 붙기 lot_lower.early 와 같은 기준). 규칙 (reach) 은 그대로. 붙은 자리에서 그 선까지 lead_near
        (카메라 바닥 그림이 시작하는 앞 거리, LineParams.near) 이상 = 탐색 첫 장에 그 선이 들어옴 (12-19 시험:
        그 조건 없이는 1 mm 앞에 붙는 길도 닿음이 됨)
      - join_lead: 그 최소 앞 거리 하나 (주행 join_reach 와 학습 환경 look_env 가 같이 씀, 12-20 사용자 카드
        "한 기준으로 묶기": 따로 정한 학습 값 0.12~0.22 가 U 턴 P1 (0.10 앞) 을 못 닿는 칸으로 가르침.
        시뮬 녹화 재기 (tools/learn/look/look_lead.py): 붙는 길 끝 기준 약 0.05 m 부터 잡음).
        비교는 경로 점 간격 반 (2.5 mm) 을 둠 (12-20 사용자 카드 "5 mm 단위로 비교": v28 U 턴 P1 이 기준과
        같은 0.10 이라 녹화 자세 0.1 mm 차이로 닿음이 뒤집힘)
실행: 라이브러리 (lot_center, lot_lower, test_lot_center, test_lot_lower)
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 벡터

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.lot_look import slot_boxes  # 칸 자리
from pinky_wall_parking_maneuver.lot_map import search_start, travel  # 평행 탐색
from pinky_wall_parking_maneuver.lot_perp import search_line  # 직각 탐색 길
from pinky_wall_parking_maneuver.lot_route import (
    at_speed,  # 탐색 속도
    forward,  # 전진만 경로
    lane_change,  # 평행 탐색 시작으로 옮김
)


def join_lead(near, cp):
    """Return the least lead (m) from the join pose to a slot's front line for the
    slot to be caught: the floor picture starts near ahead (LineParams.near), at
    least one path step, less half a path step (paths are known to one step: a
    smaller difference must not flip the answer, see the file header).
    """
    return max(float(near), cp.step) - cp.step / 2


class LotReach:
    """Reach checks of the lane-center drives (mixin of LotDrive)."""

    lead_min = 0.0  # 평행 탐색 시작 최소 앞 거리 (m, lot_center.use_center)
    lead_near = 0.0  # 곧바로 붙을 때 칸 앞 선까지 최소 앞 거리 (m, lot_brain.use_brain)

    def reach(self, name, slot, odom):
        """Return how far ahead (m) slot of row name starts if its row search can be
        reached forward from odom before it, else None (self.yaw = lane heading).
        """
        box = dict(slot_boxes(self.lot, name, self.yaw))[slot]
        u = np.array([np.cos(self.yaw), np.sin(self.yaw)])
        pose = self.to_map(odom)
        ahead = float(u @ (np.array(box[:2]) - pose[:2])) - box[4] / 2  # 칸 앞 선
        lead = max(self.lead_min, self.cp.step)  # 탐색 시작 = 칸 앞 선보다 lead 앞
        if name in self.lot.perp:
            end = search_line(self.lot, self.lot.perp[name], self.offset)[1]
            q = np.array(end[:2]) + u * (
                ahead - lead - float(u @ (np.array(end[:2]) - pose[:2]))
            )
            goal = (float(q[0]), float(q[1]), end[2])
        else:  # 평행: 그 칸 앞 나눔 선 앞
            row, at = self.lot.rows[name], self.front_at(name, slot)
            goal = search_start(row, self.yaw, self.offset, lead, at)
        if ahead <= lead or not forward(odom, self.to_odom(goal), self.cp):
            return None
        return ahead

    def front_at(self, name, slot):
        """Return the station (m along parallel row name, lot_map.stations) of the
        divider in front of slot (heading self.yaw).
        """
        box, row = dict(slot_boxes(self.lot, name, self.yaw))[slot], self.lot.rows[name]
        u = travel(row, self.yaw)
        return float(u @ (np.array(box[:2]) - row.lane[0])) - box[4] / 2

    def join_reach(self, name, slot, odom):
        """Return how far ahead (m) slot of row name starts if the straight join onto
        its row search line (the path center_pick drives) lands before that slot's
        front line, else None (no lead_min, see the file header).
        """
        box = dict(slot_boxes(self.lot, name, self.yaw))[slot]
        u = np.array([np.cos(self.yaw), np.sin(self.yaw)])
        pose = self.to_map(odom)
        ahead = float(u @ (np.array(box[:2]) - pose[:2])) - box[4] / 2  # 칸 앞 선
        if name in self.lot.perp:
            goal = self.row_join(name, odom)[1]
            lead = (
                None
                if goal is None
                else ahead - float(u @ (np.array(goal[:2]) - pose[:2]))
            )
        else:  # 평행: 그 칸 앞 나눔 선 앞 (lane_enter 와 같은 길)
            row, at = self.lot.rows[name], self.front_at(name, slot)
            args = (self.offset, self.lead_max, self.cp, at)
            gears, lead, _ = lane_change(odom, pose, self.to_odom, row, *args)
            lead = lead if gears else None
        near = join_lead(self.lead_near, self.cp)
        return ahead if lead is not None and lead >= near else None

    def row_join(self, name, odom):
        """Return (gears, map pose) onto perpendicular row name's search line at the
        nearest point reachable forward from odom (join_on; the same for every slot
        of the row, kept for the last odom).
        """
        key = (name, *map(float, odom))
        if getattr(self, 'joined_at', (None,))[0] != key:
            line = search_line(self.lot, self.lot.perp[name], self.offset)
            self.joined_at = (key, self.join_on(odom, line))
        return self.joined_at[1]

    def join_search(self, odom):
        """Return (gears, map pose) onto the row search line at the nearest point
        reachable forward (the join pose = search frame, see the file header).
        """
        gears, goal = self.join_on(odom, self.line)
        return (gears, goal) if gears else (None, self.line[1])

    def join_on(self, odom, line):
        """Return (gears, map pose) onto the search line (start, end) at the nearest
        point ahead reachable forward at search speed, or (None, None).
        """
        end = line[1]
        u = np.array([np.cos(end[2]), np.sin(end[2])])
        back = float(u @ (np.array(end[:2]) - self.to_map(odom)[:2]))
        slow = at_speed(self.cp, self.cruise)
        for k in np.arange(back, 0.0, -self.cp.step):
            p = np.array(end[:2]) - u * k
            goal = (float(p[0]), float(p[1]), end[2])
            if gears := forward(odom, self.to_odom(goal), slow):
                return gears, goal
        return None, None
