"""tools/learn/look/look_env.py - "선을 보고 다가갈 쪽 고르기" 빠른 환경 (gymnasium, ROS 없음)

역할: 차로 하나를 달리는 핑키가 본 바닥 그림만으로 다음 움직임을 고른다 (사용자 12-17: "저기에도 주차선이
      있구나" 를 카메라로 인식 -> "저기도 확인해야겠다"; 정해진 순서로 옮기지 않음, 여러 주차장).
      회차 = 무작위 차로 하나 (look_scene). 판단 한 번에 고르는 것:
        0 = 차로 가운데로 한 걸음 직진      1 = 왼쪽 줄로 다가감      2 = 오른쪽 줄로 다가감
        3 = 후진 한 번: 그림에서 본 지나친 빈 칸을 다시 잡을 수 있는 자리까지 한 번에 물러남. 그런 칸이 안
            보이면 못 하는 움직임 (12-18: 한 걸음씩 물러나게 했더니 같은 자리를 끝없이 오감 = 맴돎)
      다가가기 = 지금 있는 기능의 결과를 흉내: 완만한 S 자로 붙음 (앞 거리 = 카메라 믿을 거리) -> 가까이서 줄
      확정 -> 탐색 선을 따라가며 붙은 자리보다 lead 넘게 앞에서 시작하는 첫 빈 칸에 주차 (끝, 성공).
      그쪽에 줄이 없거나 확정 못 하면 헛걸음, 빈 칸이 없으면 줄 끝까지 간 뒤 그 자리 (탐색 선 위) 에서 다음
      판단 (12-18 사용자: 차로 가운데로 강제로 돌아오지 않음. 그 전에 본 다른 쪽 줄이 있으면 그쪽으로 바로 다가감,
      직진이면 far 를 가는 동안 차로 가운데 쪽으로 서서히 돌아오며 앞으로, 후진은 그 옆 자리 그대로 곧게).
      차로 끝까지 가면 회차 끝 (나감): 잡을 수 있던 빈 칸이 없었을 때만 성공.
입력: map = 바닥 그림 3 장 (look_view.Mosaic.window: 밝기, 본 칸, 라이다 물체; 지나온 곳 포함),
      vec = [로봇 옆 자리 (줄 끝에서는 탐색 선), 왼쪽·오른쪽에 다가간 횟수 / 3, 뒤로 갈 수 있는
            거리, 가장 멀리 간 자리에서 물러난 거리, 후진한 거리의 합] (m). 뒤 둘 = 기억
보상: config reward (성공, 실패, 시간 s, 못 하는 움직임). 걸린 시간에 헛걸음·후진이 다 들어감.
      선을 못 본 쪽으로 다가가면 (아래 blind) 감점 = 가장 긴 차로를 끝까지 달리는 시간의 감점 (새 값 없음:
      일찍 가 봐서 아끼는 시간보다 항상 큼). 12-18: 감점 없이 강화학습을 하니 "일단 가 보기" 를 배움
      (무작위 차로 못 본 쪽 0.68 / 회).
기록: 끝 info 의 blind = 그쪽 줄의 선을 카메라로 보기 전에 (본 선 칸 < oracle.seen_cells) 그쪽으로 다가간
      횟수 (사용자 12-17: 못 본 쪽으로는 움직이지 않는지 숫자로 확인). 막지는 않고 셈.
실행: 라이브러리 (look_oracle.py, look_train.py, look_eval.py). 값: config/look.yaml
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import gymnasium as gym  # 환경 틀
import numpy as np  # 관측
from look_rows import back_spot  # 물러날 자리
from look_scene import REPO, SIDES, load_cfg, sample_lane  # 장면
from look_view import Mosaic, View, shape  # 바닥 그림
from pinky_wall_parking_maneuver.search_params import DEFAULTS  # 확정 허용 오차
from pinky_wall_parking_vision.arrow_find import ArrowEye  # 카메라 믿을 거리

FORWARD, LEFT, RIGHT, REVERSE = range(4)
BACK_START = (
    4  # 비교 기준 (look_oracle.Fixed) 만 쓰는 '출발 자리까지 후진' (모델의 행동 아님)
)
SIDE = {LEFT: 1, RIGHT: -1}


class LookEnv(gym.Env):
    """One lane: drive on, approach a side, or back up, from the floor seen so far."""

    def __init__(self, cfg=None, preset=None):
        self.cfg, self.preset = cfg or load_cfg(), preset
        cam = f'{REPO}/{self.cfg["camera_file"]}'
        files = [f and f'{REPO}/{f}' for f in self.cfg['view_cameras']]
        self.views = [View(f, self.cfg['grid']) for f in files]  # 회차마다 하나
        self.view = self.views[0]
        self.far = ArrowEye(cam, DEFAULTS['confirm_tol']).far  # 가까이서 믿는 거리
        c = self.cfg  # 못 본 쪽 감점 = 가장 긴 차로를 끝까지 달리는 시간의 감점
        self.blind_r = (
            c['reward']['time_per_s'] * c['lane']['length'][1] / c['drive']['v']
        )
        self.action_space = gym.spaces.Discrete(4)
        self.observation_space = gym.spaces.Dict(
            {
                'map': gym.spaces.Box(0, 255, shape(self.cfg), np.uint8),
                'vec': gym.spaces.Box(-np.inf, np.inf, (6,), np.float32),
            }
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        o = options or {}
        self.lane = sample_lane(self.np_random, self.cfg, o.get('preset', self.preset))
        self.view = self.views[int(self.np_random.integers(len(self.views)))]
        self.mos = Mosaic(self.view, self.lane, self.cfg, self.np_random)
        self.x, self.t, self.steps = self.lane.start, 0.0, 0
        self.tried = dict.fromkeys(SIDES, 0)  # 쪽마다 다가간 횟수 (주차 못 한)
        self.wasted, self.backs = 0, 0  # 헛걸음, 후진 횟수 (평가용)
        self.top, self.backed = (
            self.x,
            0.0,
        )  # 가장 멀리 간 자리, 후진한 거리의 합 (기억)
        self.blind = 0  # 선을 못 본 쪽으로 다가간 횟수 (평가용)
        self.y = self.lane.lateral  # 로봇 옆 자리 (줄 끝에서는 그 탐색 선)
        self.see(self.x, self.y)
        return self.obs(), {}

    # --- 보기 ---------------------------------------------------------------------
    def see(self, x, y):
        self.mos.look(x, y)
        self.mos.scan(x, y)

    def obs(self):
        lane = self.lane  # 뒤로 갈 수 있는 거리 = 출발 자리까지
        vec = [self.y, self.tried[1] / 3, self.tried[-1] / 3, self.x - lane.start]
        vec += [self.top - self.x, self.backed]
        dx, dy = self.np_random.uniform(-1, 1, 2) * self.cfg['grid']['window']['shift']
        pic = self.mos.window(self.x + dx, dy)  # 자세와 그림의 어긋남 (look.yaml)
        return {'map': pic, 'vec': np.array(vec, np.float32)}

    # --- 장면의 참값 (정답 판단, 결과 계산) -----------------------------------------
    def catch(self, side, x, lead=None):
        """Return the first free slot number of the row on side that an approach
        started at x would park in (its start line at least lead ahead of where the
        robot arrives), or None.
        """
        row = self.lane.rows[side]
        if row is None:
            return None
        at = x + self.far + (self.lane.lead if lead is None else lead)
        return next((k for k in row.free() if row.slot_x(k) >= at), None)

    def reachable(self):
        """Return True if some free slot could still be parked in from the lane start
        (with the largest lead: the judge does not know the lead of this lane).
        """
        lead = self.cfg['approach']['lead'][1]
        return any(self.catch(s, self.lane.start, lead) is not None for s in SIDES)

    # --- 한 걸음 ------------------------------------------------------------------
    def step(self, action):
        d, self.steps = self.cfg['drive'], self.steps + 1
        if action in SIDE:
            was = self.blind
            out = self.approach(SIDE[action])
            if self.blind > was:  # 선을 못 본 쪽으로 다가감: 감점 (file header 보상)
                out = (out[0], out[1] + self.blind_r, *out[2:])
        elif action == REVERSE:
            spot = back_spot(self)
            out = self.move(0.0 if spot is None else spot - self.x)
        elif action == BACK_START:
            out = self.move(self.lane.start - self.x)
        else:
            out = self.move(d['step'])
        if not out[2] and self.steps >= d['max_steps']:
            return self.finish(False, 'MAX_STEPS')
        return out

    def move(self, dx):
        """Drive dx along the lane center (dx < 0 = back)."""
        if dx == 0.0:  # 물러날 곳이 없음 (출발 자리, 본 지나친 빈 칸 없음)
            return self.cannot()
        self.x, self.t = self.x + dx, self.t + abs(dx) / self.cfg['drive']['v']
        self.backs, self.backed = self.backs + (dx < 0), self.backed + max(-dx, 0.0)
        self.top = max(self.top, self.x)
        if dx > 0:  # 앞으로 가며 far 동안 차로 가운데 쪽으로 (줄 끝에서 직진)
            self.y += (self.lane.lateral - self.y) * min(1.0, dx / self.far)
        if self.x >= self.lane.length:
            return self.finish(not self.reachable(), 'EXIT')
        self.see(self.x, self.y)
        return self.obs(), 0.0, False, False, {}

    def cannot(self):
        """Do a move that cannot be done: penalty, and one step on instead (12-18: with
        no move the picture stays the same, so the model chose it again until the
        step limit).
        """
        o, r, *rest = self.move(self.cfg['drive']['step'])
        return (o, r + self.cfg['reward']['bad_action'], *rest)

    def approach(self, side):
        """Approach the row on side with the existing functions (see file header)."""
        a, row, v = self.cfg['approach'], self.lane.rows[side], self.cfg['drive']['v']
        if self.x + 2 * self.far > self.lane.length:  # 붙을 길이가 안 남음
            return self.cannot()
        self.blind += self.mos.seen_cells(side) < self.cfg['oracle']['seen_cells']
        ent = row.ent if row else self.view.g['side'] / 2
        off, at = side * (ent - a['offset']), self.x + self.far  # 붙은 자리
        for f in np.linspace(0.0, 1.0, a['poses']):  # 옮겨 가며 봄 (S 자)
            self.see(self.x + f * self.far, self.y + f * (off - self.y))
        found = (
            row is not None
            and row.x1 > at + self.view.g['view']['near']
            and row.x0
            < at + 2 * self.far  # 붙어서 far 더 가는 동안 줄 선이 믿을 거리 안
            and self.np_random.random() >= a['miss_p']
        )
        k = self.catch(side, self.x) if found else None
        end = at + self.far if not found else row.slot_x(k) if k is not None else row.x1
        end = min(end, self.lane.length)
        for x in np.arange(at, end, self.cfg['drive']['step']):  # 탐색 선을 따라가며 봄
            self.see(x, off)
        self.t += (end - self.x) / v
        self.x, self.top = end, max(self.top, end)
        if k is not None:
            self.t += a['park_t'][row.kind]
            return self.finish(True, 'PARKED', side=side, slot=k)
        self.tried[side] += 1
        self.wasted += not found
        self.y = off  # 줄 끝 (탐색 선 위) 에서 다음 판단
        if self.x >= self.lane.length:
            return self.finish(not self.reachable(), 'EXIT')
        self.see(self.x, self.y)
        return self.obs(), 0.0, False, False, {'found': bool(found)}

    def finish(self, ok, result, **info):
        rw = self.cfg['reward']
        r = (rw['success'] if ok else rw['fail']) + rw['time_per_s'] * self.t
        info.update(ok=bool(ok), result=result, time=self.t, wasted=self.wasted)
        info.update(backs=self.backs, steps=self.steps, blind=self.blind)
        return self.obs(), r, True, False, info
