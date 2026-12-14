"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_center.py

입구 차로 가운데를 달리며 라이다로 양쪽 칸을 보고, 빈 칸이 보이면 그 줄로 옮겨 붙기

역할: LotDrive (lot_drive.py) 가 상속하는 부분 (use_center 로 켬, 줄 선택 룰 rows 와 함께). ROS 미사용.
      켜면 입구 차로의 줄 (예 N, PAR) 을 출발 때 한 번 고르지 않고, 차로 가운데 (입구 화살표 선, U 턴 화살표 꼬리
      까지) 를 탐색 속도로 달리며 라이다 (lot_look.LaneLook, 노드가 넣음) 가 본 칸으로 고른다:
      0. 가운데 주행 끝 = 첫 U 턴 화살표에 전진으로 올라탈 수 있는 마지막 자리 (lane_end)
      1. 빈 칸 (free) 마다 "지금 전진으로 그 줄 탐색에 칸보다 먼저 닿는가" 를 경로로 계산 (새 숫자 없음):
         직각 = 탐색 선 위의 칸 앞 선 자리까지 전진 경로가 있음, 평행 = 탐색 시작 (첫 나눔 선 앞) 까지 있음
      2. 닿는 빈 칸이 있으면 가장 먼저 닿는 칸 (같으면 직각) 의 줄로 옮겨 붙음 = 지금의 카메라 탐색·주차
         (직각 = 탐색 선에 올라서는 경로 + 탐색 선 끝까지, 평행 = 차선 바꿈 ENTER) -> 그 줄로 차로 끝까지
      3. 못 닿는 빈 칸 = "지나감" 기록 (slot_passed, 한 번). 지나친 칸은 다시 보지 않음 (후진 없음)
      4. 마지막 줄 (rows 에 적힌 이 차로 마지막) 은 카메라 탐색이 판단하던 줄: 다른 줄에 아직 닿을 수 있는
         모르는 칸 (unseen) 이 없고 이 줄에 차지 않은 칸이 남았으면, 닿을 수 있는 동안 그 줄로 감
      5. 차로 끝까지 고르지 못함 = 이 차로에 빈 칸 없음 -> U 턴 (after_row, 지금과 같음)
      판단은 로봇이 라이다 격자 하나 (lot_look) 만큼 움직일 때마다. 상태 이름은 ENTER 그대로 (지도 길).
실행: 라이브러리 (lot_drive, test_lot_center)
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
    heading,  # 화살표 방향
    join_line,  # U 턴 화살표 올라타기
    legs,  # U 턴 화살표 순서
)


class LotCenter:
    """Lane-center drive that picks the row from the lidar look (mixin of LotDrive)."""

    eye = None  # (줄 이름, 진행 yaw) -> {칸: free / taken / unseen}, None = 끔
    lane = None  # 가운데 주행 중인 차로의 줄 이름들 (None = 가운데 주행 아님)

    def use_center(self, eye, cell):
        """Drive the entry lane center and pick the row from eye (see the header);
        cell = how far the robot moves between two looks (m, the lidar grid).
        """
        self.eye, self.cell = eye, float(cell)

    def center_start(self, odom, names):
        """Start along the entry lane center to the first U-turn arrow tail. Return
        False if the map has no such lane (no entry or U-turn arrow).
        """
        if self.lot.entry is None or not self.lot.uturn:
            return False
        yaw = heading(self.lot.entry)[1]
        end = self.lane_end(yaw)
        gears = end and forward(odom, self.to_odom(end), at_speed(self.cp, self.cruise))
        if not gears:
            return False
        self.lane, self.yaw, self.passed, self.at = list(names), yaw, set(), None
        self.record('start', rule='center: pick the row from the lidar look')
        self.drive('ENTER', 'center', gears, end, at_speed(self.cp, self.cruise))
        return True

    def lane_end(self, yaw):
        """Return the last map pose on the lane center (entry arrow line) from which
        the first U-turn arrow can be joined forward (lot_uturn.next_leg), or None.
        """
        route = legs(self.lot)[0]
        if not route:
            return None
        line, toward = route[0]
        tail = np.asarray(line[0], float)
        u = np.array([np.cos(yaw), np.sin(yaw)])
        lanes = [r.lane for r in self.lot.rows.values()]  # 칸 줄 경계 (lot_uturn)
        far = float(u @ (tail - np.asarray(self.lot.entry[1], float)))
        for k in np.arange(self.cp.turn_radius, far, self.cp.step):  # 꼬리에서 뒤로
            p = tail - u * k
            end = (float(p[0]), float(p[1]), yaw)
            o = self.to_odom(end)
            if join_line(
                o, end, (self.to_odom, self.to_map), line, toward, self.cp, lanes
            )[0]:
                return end
        return None

    def center_step(self, odom):
        """Look and maybe move onto a row; at the lane end without one, U-turn.
        Return True when the lane center drive ended this tick.
        """
        if self.follow.done:  # 차로 끝: 고른 줄 없음
            self.lane = None
            self.after_row('center: no reachable free slot on the entry lane', odom)
            return True
        if (
            self.at is not None
            and np.hypot(*np.subtract(odom[:2], self.at)) < self.cell
        ):
            return False
        self.at = odom[:2]
        looks = {n: self.eye(n, self.yaw) for n in self.lane}
        free, unseen = [], False
        for name, states in looks.items():
            for slot, state in states.items():
                if (name, slot) in self.passed or state == 'taken':
                    continue
                ahead = self.reach(name, slot, odom)
                if ahead is None:
                    self.passed.add((name, slot))
                    if state == 'free':
                        self.record('slot_passed', row=name, slot=slot)
                elif state == 'free':
                    free.append((ahead, name not in self.lot.perp, name, slot))
                elif name != self.lane[-1]:
                    unseen = True  # 다른 줄에 아직 닿을 수 있는 모르는 칸
        last = self.lane[-1]
        rest = [s for (n, s) in self.unsettled(looks) if n == last]
        if free:
            _, _, name, slot = min(free)
            return self.center_pick(odom, name, looks, f'free slot {slot} reachable')
        if rest and not unseen:
            return self.center_pick(odom, last, looks, 'last row: camera decides')
        return False

    def unsettled(self, looks):
        """Return the (row, slot) still to be looked at: not taken, not passed."""
        return [
            (n, s)
            for n, states in looks.items()
            for s, st in states.items()
            if st != 'taken' and (n, s) not in self.passed
        ]

    def reach(self, name, slot, odom):
        """Return how far ahead (m) slot of row name starts if its row search can be
        reached forward from odom before it, else None.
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

    def center_pick(self, odom, name, looks, rule):
        """Leave the lane center onto row name (record the decision and the look)."""
        self.lane = None
        self.set_row(name)
        self.record(
            'row_pick',
            decision={
                'name': 'row',
                'options': list(looks),
                'choice': name,
                'rule': f'center: {rule}',
                'look': looks,
                'passed': sorted(f'{n}:{s}' for n, s in self.passed),
            },
        )
        if self.search:  # 직각: 탐색 선에 올라서서 끝까지 (lot_seen)
            return self.start_search(odom, self.join_search(odom)) or True
        self.lane_enter(odom)
        return True

    def join_search(self, odom):
        """Return (gears, map pose) onto the row search line at the nearest point
        reachable forward (as lot_seen.search_path, but kept as the join pose).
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
