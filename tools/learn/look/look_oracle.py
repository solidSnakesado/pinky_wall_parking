"""tools/learn/look/look_oracle.py - 따라 할 정답 판단 (그림에 있는 것에만 기댐) 과 비교 기준 (정해진 순서)

역할: 1. oracle = 모방 학습이 따라 할 판단. 빈 칸은 장면의 참값에서 읽지만 "모델의 그림에 있는 칸" 만 쓴다:
         카메라가 그 칸의 두 나눔 선을 봤거나 라이다로 빈 칸 (look_rows.known).
         (12-17: 그림 밖 0.58 ~ 1.2 m 앞의 빈 칸에 기댄 정답은 모델이 배우지 못함 -> 성공률 59 %)
         - 본 빈 칸 중 지금 다가가면 잡는 칸이 있으면 그쪽으로 다가감 (양쪽 다면 먼저 주차하는 쪽)
         - 그런 칸이 없고 그쪽에 잡을 빈 칸이 있는데 카메라가 그 칸 선을 못 봤으면 (12-20: 전엔 줄 단위) 그 칸 쪽으로 돌아
           보기 (돌 쪽 = look_spin.spin_to: 차로 위면 줄 쪽, 돌아 들어올 때는 차로 앞쪽). 단 한 걸음 더 가도
           그 칸을 잡으면 안 봄 (앞으로 가며 카메라가 봄; 12-19 셈: 늘 보면 성공률 같고 14 s 느림)
           (12-19 승인; 그쪽을 far 안에서 이미 봤거나 돌 자리가 없으면 안 봄, look_spin)
         - 그런 칸은 없고, 본 빈 칸을 이미 지나쳤으며 (창 뒤쪽 안) 물러나면 잡을 수 있으면 후진
           (본 빈 칸·물러날 자리는 환경과 같은 함수: look_rows.known, back_spot)
         - 그 밖 (줄이 안 보임, 본 칸이 다 참, 못 잡음) = 직진
         붙은 자리에서 칸 시작까지의 앞 거리 = env.lead (주행과 같은 lot_reach.join_lead).
         붙는 자리 = env.arrive (차로 위 = 앞 far, 옆에서 돌아 들어올 때 = 꺾음 길 끝, look_turn).
      2. Fixed = 지금 실물의 정해진 순서를 같은 환경에 옮긴 비교 기준: 본 것과 상관없이 출발하면 왼쪽으로
         다가감 -> 주차 못 하면 출발 자리까지 후진 -> 오른쪽으로 다가감 -> 남은 차로는 직진.
실행: 라이브러리 (look_train.py, look_eval.py, test_look_env.py)
"""

# --- 이 폴더 -----------------------------------------------------------------------
from look_env import BACK_START, FORWARD, LEFT, LOOK_L, LOOK_R, REVERSE, RIGHT
from look_rows import back_spot, known, slot_seen  # 그림에 있는 빈 칸, 물러날 자리
from look_scene import SIDES  # 쪽

ACT, LOOK = {1: LEFT, -1: RIGHT}, {1: LOOK_L, -1: LOOK_R}  # 다가갈 줄 쪽, 돌 쪽


def oracle(env):
    """Return the action to imitate at the env's current state (file header 1)."""
    at, go, peek = env.arrive() + env.lead, [], []  # 붙은 자리 + lead (look_turn)
    for side in SIDES if env.x + 2 * env.far <= env.lane.length else ():  # 길 남음
        row = env.lane.rows[side]
        ahead = [row.slot_x(k) for k in known(env, side)]
        ahead = [x - env.x for x in ahead if x >= at]
        if ahead:
            go.append((min(ahead), ACT[side]))  # 주차까지 갈 거리
        elif (k := look_worth(env, side)) is not None:
            peek.append((row.slot_x(k), LOOK[env.spin_to(row, k)]))
    if go or peek:
        return min(go or peek)[1]
    return REVERSE if back_spot(env) is not None else FORWARD


def look_worth(env, side):
    """Return the slot to catch on side that a look would show, or None (header 1)."""
    k = env.catch(side, env.arrive())
    if k is None or slot_seen(env, env.lane.rows[side], k):
        return None
    if env.catch(side, env.arrive_on()) == k:  # 한 걸음 더 가도 잡음: 앞으로 보며
        return None
    s = env.spin_to(env.lane.rows[side], k)
    return None if env.looked_near(s, env.far) or env.spin_room() <= 0.0 else k


class Fixed:
    """The fixed order of today's drive: left, back to the start, right, then on."""

    def reset(self):
        self.stage = 0

    def act(self, env):
        if self.stage == 0:  # 본 것과 상관없이 먼저 왼쪽
            self.stage = 1
            return LEFT
        if self.stage == 1:  # 출발 자리까지 후진
            if env.x > env.lane.start:
                return BACK_START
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
