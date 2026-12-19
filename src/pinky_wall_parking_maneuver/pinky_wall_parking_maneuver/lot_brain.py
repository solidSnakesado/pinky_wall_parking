"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_brain.py

차로 가운데 주행에서 줄 고르기를 학습 모델에게 맡기기 (사용자 12-18 승인: 상위 판단만 모델, 길·탐색·주차는 규칙)

역할: LotCenter (lot_center.py) 가 상속하는 부분 (use_brain 으로 켬, 기본 꺼짐 = 지금 규칙 그대로). ROS 미사용.
      모델은 다른 프로그램 (tools/learn/look/look_pick_node.py, 학습 도구가 있는 파이썬) 이 돌리고, 차로를 한 걸음
      (5 cm) 갈 때마다 고른 것을 보낸다 (brain_in). 받은 선택대로 지금 있는 기능을 부른다:
        0 직진   = 그대로 차로 가운데를 달림
        1 왼쪽, 2 오른쪽 = 그쪽 줄 (차로 진행 방향 기준) 로 옮겨 붙음 = 규칙과 같은 center_pick (직각 = 탐색 선,
                   평행 = 그 칸 앞 탐색 선). 칸 = 그쪽 줄에서 아직 닿는 첫 칸 (빈 칸 판단은 카메라 탐색이 함)
        3 후진   = 라이다가 본 지나친 빈 칸 (slot_passed) 중 가운데가 그림 뒤쪽 폭
                   (back_window) 안인 가장 가까운 칸에 다시 닿는 자리 (두 격자 더 가도
                   닿는 자리, one_more 와 같은 뜻) 까지 곧게 후진한 뒤 차로 끝까지 다시 달림
                   (학습 환경 look_rows.back_spot 과 같은 뜻). 후진 거리 한도 = room(odom)
                   = 지금 라이다로 본 뒤쪽 빈 거리 (lot_guard.back_room). 12-18 try4: 후진
                   거리를 0.8 m 로 막아 N 끝에서 B (0.99 m) 를 못 감, 사용자: 정한 숫자 대신
                   뒤로 얼마나 갈 수 있는지 보고 정함. 후진 중 뒤 감시 = lot_guard (swept_hit)
      못 하는 선택 (그쪽 줄 없음, 닿는 칸 없음, 물러날 칸 없음) 은 기록만 하고 그대로 달림 (학습 환경과 같음).
      모델이 고른 줄을 빈 칸 없이 끝까지 보면 그 줄 끝에서 모델에게 다시 물음 (lot_brain_row, 차로로 강제 복귀 없음).
      선택마다 lot_drive/debug 에 brain 기록 (차로 x, 선택, 확률, 한 것). 차로마다 처음 고를 때 brain_lane 기록
      (지금 지도 자세 map + 그때 odom + 차로 방향) = 모델 프로그램이 odom 으로 지도 자세를 이어 셈.
실행: 라이브러리 (lot_center, test_lot_brain)
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 벡터

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.lot_brain_row import FRESH, LotBrainRow  # 줄 끝
from pinky_wall_parking_maneuver.lot_look import slot_boxes  # 칸 자리
from pinky_wall_parking_maneuver.lot_route import at_speed, forward  # 전진 길

NAMES = ('forward', 'left', 'right', 'back')  # 모델 행동 0~3 (look_env)


class LotBrain(LotBrainRow):
    """Row picking by the learned model on the lane centers (mixin of LotCenter)."""

    brain = None  # 받은 선택 (dict), None = 끔
    backing, back_window = False, 0.0

    def use_brain(self, back_window, room):
        """Let the model pick (see the header); back_window = how far back the model
        picture reaches (m): a passed slot farther back is not backed to; room(odom) =
        how far the robot can back up from odom now (m, lidar).
        """
        self.brain, self.back_window, self.used = {}, float(back_window), -1.0
        self.room = room
        self.brain_lane = None  # brain_lane 을 알린 차로 상태

    def brain_in(self, pick):
        """Store a pick from the model program: {'lane': state, 'x', 'a', 'p', 't'}."""
        if self.brain is not None:
            self.brain = pick

    def brain_take(self):
        """Return the newest unused pick for this lane state, or None."""
        p = self.brain or {}
        if p.get('lane') != self.state or p.get('t', -1.0) <= self.used:
            return None
        self.used = p['t']
        return p if self.t - p['t'] <= FRESH else None

    def brain_resume(self, odom):
        """While a model back up runs, do nothing else (return True); when it ends,
        drive the lane center on to its end (event brain_resume, not center: the model
        program starts a lane on center).
        """
        if not self.backing:
            return False
        if self.follow.done:
            self.backing, self.at = False, None
            cp = at_speed(self.cp, self.cruise)
            end = self.to_odom(self.lane_way)
            self.drive(
                self.state, 'brain_resume', forward(odom, end, cp), self.lane_way, cp
            )
            self.passed = {k for k in self.passed if self.reach(*k, odom) is None}
        return True

    def brain_step(self, odom, looks):
        """Act on the model's pick (see the header). Return True if the lane center
        drive ended this tick.
        """
        if self.brain_lane != self.state:  # 모델 프로그램에 차로 시작 자세 알림
            self.brain_lane = self.state
            pose = self.to_map(odom)  # 지금 자세 (기록의 pose 는 틱 처음 값)
            self.record(
                'brain_lane',
                map=[float(v) for v in pose],
                odom=[float(v) for v in odom],
                yaw=float(self.yaw),
            )
        p = self.brain_take()
        if p is None or p['a'] == 0:
            return False
        return self.brain_act(odom, looks, p)[0]

    def brain_act(self, odom, looks, p):
        """Do pick p (1 left, 2 right, 3 back). Return (lane drive ended this tick,
        done = False if it could not be done: only recorded).
        """
        a = p['a']
        if a in (1, 2):
            pick = self.side_slot(odom, looks, 1 if a == 1 else -1)
            if pick is not None:
                self.brain_note(p, f'row {pick[0]} slot {pick[1]}')
                self.brain_keep()  # 그 줄 끝에서 돌아올 차로 (lot_brain_row)
                return self.center_pick(odom, pick, looks, f'model {NAMES[a]}'), True
        elif a == 3:
            k = self.back_length(odom, looks)
            if k is not None:
                self.brain_note(p, f'back {k:.3f}')
                return self.brain_back(odom, k), True
        why = self.back_why if a == 3 else {}  # 후진을 못 한 까닭 (기록)
        self.brain_note(p, 'cannot', **why)
        return False, False

    def brain_note(self, p, what, **why):
        probs = [round(float(v), 3) for v in p.get('p', [])]
        self.record(
            'brain', choice=NAMES[p['a']], x=p.get('x'), p=probs, did=what, **why
        )

    def side_slot(self, odom, looks, side):
        """Return (row, slot): the first still reachable slot of a lane row on side
        (+1 left of the lane heading), not seen taken if one is; or None.
        """
        u = np.array([np.cos(self.yaw), np.sin(self.yaw)])
        pos, best = np.asarray(self.to_map(odom)[:2], float), []
        for name in self.lane or []:
            boxes = [
                b[:2] for _, b in slot_boxes(self.lot, name, self.yaw)
            ]  # 직각·평행
            q = np.mean(np.asarray(boxes, float), axis=0) - pos
            if np.sign(u[0] * q[1] - u[1] * q[0]) != side:
                continue
            for slot, state in looks.get(name, {}).items():
                ahead = self.reach(name, slot, odom)
                if ahead is not None:
                    best.append((state == 'taken', ahead, name, slot))
        return min(best)[2:] if best else None

    def back_length(self, odom, looks):
        """Return how far to back up (m) to reach again the nearest passed slot the
        lidar saw free with its center inside the picture's back window, within the
        room behind seen now; or None.
        """
        x, y, a = self.to_map(odom)
        u, pos = np.array([np.cos(a), np.sin(a)]), np.array([x, y])
        box = {
            (n, s): np.asarray(b[:2], float)
            for n in self.lane or []
            for s, b in slot_boxes(self.lot, n, self.yaw)
        }
        free = [  # 그림 뒤쪽 폭 안 (앞쪽은 그림 안)
            k
            for k in self.passed
            if looks.get(k[0], {}).get(k[1]) == 'free'
            and k in box
            and (pos - box[k]) @ u <= self.back_window
        ]
        room = self.room(odom) if free else 0.0
        self.back_why = {  # 못 하면 brain 기록에 남김 (지나친 칸의 라이다 판단, 뒤 빈 거리)
            'passed': {
                f'{n}:{s}': looks.get(n, {}).get(s) for n, s in sorted(self.passed)
            },
            'free': [f'{n}:{s}' for n, s in free],
            'room': round(float(room), 3),
        }
        for k in np.arange(self.cell, room + self.cell / 2, self.cell):
            # 두 격자 더 가도 닿는 자리 (따라가기 오차)
            back = self.one_more(odom, 2 * self.cell - k)
            if any(self.reach(n, s, back) is not None for n, s in free):
                return float(k)
        return None

    def brain_back(self, odom, k):
        """Back straight k (m) along the robot heading; then brain_resume."""
        u = np.array([np.cos(odom[2]), np.sin(odom[2])])
        s = np.arange(0.0, k + self.cp.step / 2, self.cp.step)
        pts = np.column_stack(
            [np.asarray(odom[:2]) - np.outer(s, u), np.full(len(s), odom[2])]
        )
        goal = self.to_map((*map(float, pts[-1, :2]), float(odom[2])))
        self.backing = True
        self.drive(
            self.state, 'brain_back', [(pts, -1)], goal, at_speed(self.cp, self.cruise)
        )
        return False
