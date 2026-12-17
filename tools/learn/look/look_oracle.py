"""tools/learn/look/look_oracle.py - 따라 할 정답 판단 (그림에 있는 것에만 기댐) 과 비교 기준 (정해진 순서)

역할: 1. oracle = 모방 학습이 따라 할 판단. 빈 칸은 장면의 참값에서 읽지만 "모델의 그림에 있는 칸" 만 쓴다:
         카메라가 그 줄의 선을 충분히 봤고 (config oracle.seen_cells), 칸의 시작 선이 본 선 범위 안.
         (12-17: 그림 밖 0.58 ~ 1.2 m 앞의 빈 칸에 기댄 정답은 모델이 배우지 못함 -> 성공률 59 %)
         - 본 빈 칸 중 지금 다가가면 잡는 칸이 있으면 그쪽으로 다가감 (양쪽 다면 먼저 주차하는 쪽)
         - 그런 칸은 없고, 본 빈 칸을 이미 지나쳤으며 (창 뒤쪽 안) 물러나면 잡을 수 있으면 후진
         - 그 밖 (줄이 안 보임, 본 칸이 다 참, 못 잡음) = 직진
         붙은 자리에서 칸 시작까지의 앞 거리 (lead) 는 차로마다 다르고 모르는 값 -> 가장 큰 값으로 판단.
      2. Fixed = 지금 실물의 정해진 순서를 같은 환경에 옮긴 비교 기준: 본 것과 상관없이 출발하면 왼쪽으로
         다가감 -> 주차 못 하면 출발 자리까지 후진 -> 오른쪽으로 다가감 -> 남은 차로는 직진.
실행: 라이브러리 (look_train.py, look_eval.py, test_look_env.py)
"""

# --- 이 폴더 -----------------------------------------------------------------------
from look_env import FORWARD, LEFT, REVERSE, RIGHT  # 움직임 번호
from look_scene import SIDES  # 쪽

ACT = {1: LEFT, -1: RIGHT}


def oracle(env):
    """Return the action to imitate at the env's current state (file header 1)."""
    lead, go, back = env.cfg['approach']['lead'][1], [], False
    seen, behind = env.cfg['oracle']['seen_cells'], env.cfg['grid']['window']['back']
    reach = env.far + lead  # 다가가는 동안 가는 앞 거리: 그보다 먼 칸부터 잡음
    room = env.x + 2 * env.far <= env.lane.length  # 다가갈 길이가 남음
    for side in SIDES:
        row = env.lane.rows[side]
        if row is None or env.mos.seen_cells(side) < seen:
            continue
        known = [k for k in row.free() if row.slot_x(k) <= env.mos.seen_to(side)]
        ahead = [row.slot_x(k) - env.x for k in known if row.slot_x(k) >= env.x + reach]
        if ahead and room:
            go.append((min(ahead), ACT[side]))  # 주차까지 갈 거리
        else:  # 지나친 본 빈 칸: 출발 자리보다 뒤로는 못 물러남
            back = back or any(
                max(reach, env.x - behind) <= row.slot_x(k) < env.x + reach
                for k in known
            )
    return min(go)[1] if go else REVERSE if back else FORWARD


class Fixed:
    """The fixed order of today's drive: left, back to the start, right, then on."""

    def reset(self):
        self.stage = 0

    def act(self, env):
        if self.stage == 0:  # 본 것과 상관없이 먼저 왼쪽
            self.stage = 1
            return LEFT
        if self.stage == 1:  # 출발 자리까지 후진
            if env.x > 0.0:
                return REVERSE
            self.stage = 2
            return RIGHT
        return FORWARD


def run(env, act, seed, options=None):
    """Play one episode with act(env) -> action. Return (final info, steps list of
    (obs, action)).
    """
    obs, _ = env.reset(seed=seed, options=options)
    steps = []
    while True:
        a = act(env)
        steps.append((obs, a))
        obs, _, done, cut, info = env.step(a)
        if done or cut:
            return info, steps
