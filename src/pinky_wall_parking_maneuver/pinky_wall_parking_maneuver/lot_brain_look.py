"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_brain_look.py

모델 행동 "왼쪽 보기 / 오른쪽 보기": 제자리에서 고개 돌리듯 돌아 바닥을 보고 되돌아오기 (사용자 12-19 승인)

역할: LotBrainTurn (lot_brain_turn.py) 이 상속하는 부분, 모델이 고를 때 (use_brain) 만. ROS 미사용.
      카메라는 앞만 보므로 옆이나 막 지나친 줄, U 턴 자리에서 차로 쪽 첫 칸 선은 안 보인다 (12-19 셈: U 턴 자리
      남향 M 선 0 칸, 차로 방향으로 돌면 93~96 칸). 그래서
      - look_start: 지금 방향에서 그쪽으로 SWEEP 까지 돌고 (SHOTS 번 나눠 그 방향마다 들름) 원래 방향으로 돌아옴.
        도는 동안 spin_cmd 가 (0, w) 만 냄. w = 탐색 속도 / 최소 회전 반경 (따라가기가 내는 가장 빠른 돌기).
        각 방향 도착 = 그 자리 각 오차가 기어 끝 판정 거리 (goal_tol) 를 반경으로 나눈 각 안
      - 끝 = brain_look_end 기록 (모델 프로그램이 바로 다시 물음). 줄 끝·U 턴 자리에서 시작했으면 다시 답을 기다림
      - 못 함 (기록만, 학습 환경과 같음): 라이다 점이 몸 모서리가 도는 원 + guard_gap 안
        (spin_room <= 0, lot_guard; 여유를 모르면 못 함),
        같은 자리 (라이다 격자 한 칸 안) 에서 같은 쪽을 이미 봄 (같은 그림 되풀이 = 맴돎)
      도는 동안 영상은 모델 프로그램이 돌린 방향 그대로 그림에 쌓음 (look_ask).
실행: 라이브러리 (lot_brain_turn, lot_guard, test_lot_brain_look; 학습 환경 tools/learn/look/look_spin)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math  # 각

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 자리

SWEEP, SHOTS = math.pi / 2, 3  # 90 도까지, 30 도마다 (사용자 12-19 승인)


def sweep_r(op):
    """Return the radius (m) the body corners sweep turning in place (ObsParams)."""
    return math.hypot(max(-op.body_x[0], op.body_x[1]), op.body_w)


def spin_time(cp, cruise):
    """Return how long (s) a whole look takes (out to SWEEP and back)."""
    return 2 * SWEEP * cp.turn_radius / cruise


class LotBrainLook:
    """Turn in place to look at a side, then back (mixin of LotBrainTurn)."""

    spin = (
        None  # 도는 중: {'marks': 남은 방향들, 'wait': 끝나면 답 기다림, 't': 지난 틱}
    )
    spin_room = None  # odom -> 도는 원 밖 첫 라이다 점까지 여유 (m, lot_guard)
    looked = ()  # 본 (쪽, odom 자리) 들

    def look_start(self, odom, side, waiting):
        """Start the look to side (+1 left); waiting = ask again at its end (row end,
        U-turn). Return False if it cannot be done (self.back_why says why).
        """
        here = np.asarray(odom[:2], float)
        again = any(
            s == side and np.hypot(*(p - here)) < self.cell for s, p in self.looked
        )
        room = self.spin_room(odom) if self.spin_room else 0.0
        if again or room <= 0.0:
            self.back_why = {'looked_here': again, 'room': round(float(room), 3)}
            return False
        self.looked = [*self.looked, (side, here)]
        a0 = float(odom[2])
        marks = [a0 + side * SWEEP * k / SHOTS for k in range(1, SHOTS + 1)] + [a0]
        self.spin = {'marks': marks, 'wait': waiting, 't': self.t}
        self.record('brain_look', side='left' if side > 0 else 'right', room=room)
        return True

    def spin_cmd(self, odom):
        """Return (0, w) while a look turns (None = no look): toward the next mark,
        reached in a tick at most (no overshoot).
        """
        if self.spin is None:
            return None
        w_max = self.cruise / self.cp.turn_radius  # spin_time 과 같은 빠르기
        dt, self.spin['t'] = self.t - self.spin['t'], self.t
        marks = self.spin['marks']
        err = math.remainder(marks[0] - odom[2], 2 * math.pi)
        if abs(err) <= self.cp.goal_tol / self.cp.turn_radius:  # 이 방향 들름
            marks.pop(0)
            if not marks:
                waiting, self.spin = self.spin['wait'], None
                self.record('brain_look_end')
                self.brain_wait = self.t if waiting else None
                return 0.0, 0.0
            err = math.remainder(marks[0] - odom[2], 2 * math.pi)
        w = min(w_max, abs(err) / dt) if dt > 0 else w_max
        return 0.0, math.copysign(w, err)
