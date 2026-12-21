"""tools/learn/look/look_turn.py - 옆에서 돌아 차로로 들어오며 고르는 회차 (U 턴 마지막 구간, 12-19)

역할: 사용자 12-19: U 턴 도중에만 닿는 칸도 모델이 고르게, 다른 주차장 모양에서도. 주행 (lot_brain_turn) 은 마지막
      U 턴 구간을 계획하는 자리 (차로 옆에서 차로 쪽을 보고 섬) 에서 묻는다. 그 자리를 LookEnv 회차의 시작으로 흉내:
      - 회차 일부 (lane.turn.p) 는 차로 출발 자리 x 에서 차로 옆 lane.turn.lateral (왼쪽 또는 오른쪽) 에 차로 쪽을
        보고 섬 (|y| 가 차로 위 옆 자리보다 훨씬 큼 = 모델이 구분할 수 있음). 그 자리에서 본 바닥만 그림에 있음
      - 어느 쪽 줄 탐색 선이나 차로 가운데에 곧게 내려와 한 번 꺾어 올라섬 = 계획기 길 꼴: 반경 R x plan_margin 의
        사분원 + runway (car_path.CarParams, 주행 계획과 같은 값: v28 아래 차로 x 0.24 -> 0.50 확인).
        올라서는 자리 = x + R x plan_margin + runway (어느 줄이든), 옆 거리가 반경보다 짧으면 그 줄로는 못 감
      - 행동: 왼쪽·오른쪽 = 그 길로 그쪽 줄에 올라선 뒤 지금 다가가기와 같은 확정·탐색·주차 (look_env.approach),
        직진 = 차로 가운데로, 후진 = 못 하는 움직임 (감점 + 차로 가운데로), 보기 = 그 자리에서 (look_spin)
      - 가는 길 (내려옴·꺾음) 에서도 돌린 카메라 시야로 바닥을 봄 (look_view.Mosaic.look 의 a)
      - 들어온 길 (U 턴 통로) 은 비어 있음: 줄 둘레의 세워진 것 (look_around, extra) 은 x + ARC 앞을 잘라냄.
        12-20 r07: 줄 뒤 벽이 차로 길이 내내 (출발 - 라이다 거리부터) 이어져, 차로 옆 0.51 에 선 로봇이 벽 뒤에
        서서 카메라·라이다가 두 줄을 못 봄 (실제 주차장은 줄 앞이 U 턴 통로)
실행: 라이브러리 (look_env.py)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import sys  # 계획기 없이 값만
import types  # 빈 모듈

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 길
from look_scene import SIDES  # 쪽
from look_spin import LookSpin  # 제자리 보기

try:  # 학습 파이썬에는 rsplan 이 없을 수 있음: 길 계산은 안 하고 CarParams 값만 읽음
    import rsplan  # noqa: F401
except ImportError:
    sys.modules['rsplan'] = types.SimpleNamespace(planner=None)
from pinky_wall_parking_maneuver.car_path import CarParams  # noqa: E402  회전 반경

CP = CarParams()
ARC = CP.turn_radius * CP.plan_margin  # 꺾음 반경 (m)


class TurnIn(LookSpin):
    """Episodes that start beside the lane, turning in (mixin of LookEnv)."""

    cp = CP  # 회전 반경 (look_spin)
    turn = 0  # 돌아 들어오는 쪽 (+1 왼쪽에서, -1 오른쪽에서), 0 = 차로 위

    def turn_reset(self, t=None):
        """Maybe start beside the lane facing it (file header); see from there.
        t = that side offset (m, + left; 0 = on the lane; None = by lane.turn).
        """
        self.spin_reset()
        c = self.cfg['lane']['turn']
        if t is None and self.np_random.random() < c['p']:
            t = self.np_random.choice(SIDES) * self.np_random.uniform(*c['lateral'])
        self.turn, a = int(np.sign(t or 0.0)), 0.0
        if self.turn:
            self.y, a = float(t), -self.turn * np.pi / 2
            self.open_way()
        self.see(self.x, self.y, a)

    def open_way(self):
        """Cut the standing boxes beside the rows before x + ARC (file header)."""
        cut, out = self.x + ARC, []
        for o in self.lane.scene.objects:
            x0, x1, y0, y1 = o['box']
            if not o.get('extra') or x0 >= cut:
                out.append(o)
            elif x1 > cut:  # 라이다 부분 (scan, 뒤쪽 줄 물체) 도 같이 자름
                o = dict(o, box=(cut, x1, y0, y1))
                if 'scan' in o:
                    sx0, sx1, sy0, sy1 = o['scan']
                    o['scan'] = (max(sx0, cut), max(sx1, cut), sy0, sy1)
                out.append(o)
        self.lane.scene.objects = out

    def arrive(self):
        """Return where an approach from here gets onto a search line (lane x)."""
        return self.x + (ARC + CP.runway if self.turn else self.far)

    def arrive_on(self):
        """Return where an approach gets onto a search line after one step on (lane
        x): the next step, or the lane center reached from the turn-in.
        """
        on = ARC + CP.runway if self.turn else self.cfg['drive']['step']
        return self.x + on + self.far

    def reachable(self):
        """Return True if some free slot could still be parked in from the start."""
        return any(self.catch(s, self.first) is not None for s in SIDES)

    def path_to(self, off):
        """See the floor on the way onto the line at side offset off. Return (lane x
        reached, path length) or None if a turn-in cannot reach it.
        """
        if not self.turn:  # 차로 위: 완만한 S 자 (앞 거리 far)
            for f in np.linspace(0.0, 1.0, self.cfg['approach']['poses']):
                self.see(self.x + f * self.far, self.y + f * (off - self.y))
            return self.x + self.far, self.far
        s = self.turn
        down = s * (self.y - off) - ARC  # 꺾기 전 곧게 내려올 거리
        if down < 0:
            return None
        step = self.cfg['drive']['step']
        for d in np.arange(0.0, down, step):  # 곧게 내려옴
            self.see(self.x, self.y - s * d, -s * np.pi / 2)
        for th in np.linspace(0.0, np.pi / 2, self.cfg['approach']['poses']):  # 꺾음
            x = self.x + ARC * (1 - np.cos(th))
            self.see(x, off + s * ARC * (1 - np.sin(th)), -s * (np.pi / 2 - th))
        return self.arrive(), down + ARC * np.pi / 2 + CP.runway

    def turn_step(self, action, side):
        """Act at the turn-in place: approach side (None = the lane center)."""
        if side is not None:
            out = self.approach(side)
            self.turn = 0
            return out
        at = self.path_to(self.lane.lateral)
        self.turn = 0
        self.t += at[1] / self.cfg['drive']['v']
        self.x, self.y = at[0], self.lane.lateral
        self.top = max(self.top, self.x)
        out = self.move_on()
        if action != 0:  # 후진 = 못 하는 움직임
            out = (out[0], out[1] + self.cfg['reward']['bad_action'], *out[2:])
        return out
