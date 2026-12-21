"""tools/learn/look/test_look_turn.py - 옆에서 돌아 들어오는 회차·제자리 보기 시험

역할: v28 아래 차로 꼴 (왼쪽 M·오른쪽 P 직각 줄, 차로 출발 0.35 m 앞부터) 에서 차로 옆 0.51 m (왼쪽) 에
      차로 쪽을 보고 선 자리 (U 턴 마지막 구간) 로 시작:
      - 처음 그림엔 줄 선이 거의 없음 (12-19 셈: 남향 M 선 0 칸)
      - 직진 = 차로 가운데로 내려와 꺾어 올라섬 (x + 반경 x plan_margin + runway), 후진 = 감점 + 같은 길
      - 왼쪽 (줄 쪽) 으로 다가가면 차로 위에서는 못 닿는 칸에 주차 (칸은 셈으로 정함)
      - 보기: 차로 앞쪽으로 돌면 (돌아 들어오는 쪽 = 왼쪽 회전) M 선이 그림에 들어옴, 자리 그대로,
        시간 = 주행의 보기 시간. 같은 자리 같은 쪽 다시 = 못 함 (감점 + 차로 가운데로)
      - 돌 원 안에 물체가 있으면 못 함
      - 정답 판단: 한 걸음 더 가면 놓치는 칸이 덜 본 쪽에 있으면 보기 -> 본 뒤 그쪽으로 다가감
실행: cd ~/pinky_wall_parking && python3 -m pytest -q tools/learn/look/test_look_turn.py
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 각
from look_env import FORWARD, LEFT, LOOK_L, REVERSE, LookEnv  # 시험 대상
from look_oracle import oracle  # 정답 판단
from look_scene import load_cfg  # 설정
from look_spin import ROOM  # 돌 원 + 여유
from look_turn import ARC, CP  # 꺾음
from pinky_wall_parking_maneuver.lot_brain_look import spin_time  # 주행 보기 시간
from pinky_wall_parking_maneuver.search_params import DEFAULTS  # 탐색 속도

CFG = load_cfg()
CFG['approach']['miss_p'] = 0.0  # 결과를 정해 두고 봄
CFG['presets']['v28_lower']['back'] = 0.0  # U 턴 묻는 자리 = 차로 x 0
ENV = LookEnv(CFG)
TURN = 0.51  # v28 아래 차로 U 턴 묻는 자리의 차로 옆 거리


def start(free=(0, 1), seed=0):
    """Reset at the turn-in place; left row free slots free, the rest taken."""
    free = {
        1: tuple(free),
        -1: (),
    }  # 물체도 이 찬 칸에 (전엔 뽑은 뒤 taken 만 바꿔 물체와 어긋남)
    ENV.reset(seed=seed, options={'preset': 'v28_lower', 'turn': TURN, 'free': free})
    return ENV


def turn_only():
    """Return the first left slot a turn-in approach catches (the lane cannot)."""
    env = start(free=range(7))
    return env.catch(1, env.first)


def test_the_turn_in_place_sees_almost_no_row_line():
    env = start()
    assert env.turn == 1 and env.y == TURN
    assert env.mos.seen_cells(1) < CFG['oracle']['seen_cells']


def test_forward_and_back_go_onto_the_lane_center():
    for a, r in ((FORWARD, 0.0), (REVERSE, CFG['reward']['bad_action'])):
        env = start()
        x0 = env.x
        _, rew, done, _, _ = env.step(a)
        assert not done and env.turn == 0 and env.y == env.lane.lateral
        assert np.isclose(env.x, x0 + ARC + CP.runway) and np.isclose(rew, r)


def test_left_parks_in_a_slot_the_lane_cannot_reach():
    k = turn_only()
    env = start(free=(k,))
    lane_at = env.x + ARC + CP.runway + env.far  # 차로 가운데로 간 뒤 다가가면
    assert env.catch(1, lane_at) is None  # 차로 위에선 못 잡음
    *_, done, _, info = env.step(LEFT)
    assert done and info['result'] == 'PARKED' and info['slot'] == k


def test_a_look_toward_the_lane_shows_the_row_and_stays():
    env = start()
    x, y, t, seen = env.x, env.y, env.t, env.mos.seen_cells(1)
    _, rew, done, _, info = env.step(LOOK_L)
    assert not done and rew == 0.0 and info['look'] == 1
    assert (env.x, env.y, env.turn) == (x, y, 1)  # 그 자리, 아직 돌아 들어오는 자리
    assert env.mos.seen_cells(1) >= CFG['oracle']['seen_cells'] > seen
    assert np.isclose(env.t - t, spin_time(CP, DEFAULTS['cruise_v']))
    _, rew, *_ = env.step(LOOK_L)  # 같은 자리 같은 쪽 다시
    assert rew == CFG['reward']['bad_action'] and env.turn == 0


def test_no_look_with_an_object_in_the_turning_circle():
    env = start()
    x, y, r = env.x, env.y, ROOM * 0.7
    box = (x + r, x + r + 0.04, y - 0.02, y + 0.02)
    near = {**env.lane.scene.objects[0], 'box': box, 'scan': box, 'round': False}
    env.lane.scene.objects.append(near)
    _, rew, *_ = env.step(LOOK_L)
    assert rew == CFG['reward']['bad_action'] and env.looks == 0


def test_the_oracle_looks_at_a_slot_it_would_lose_then_approaches():
    k = turn_only()
    env = start(free=(k,))
    assert oracle(env) == LEFT  # 라이다로 본 빈 칸 = 보지 않고 다가감 (look_rows.known)
    env = start(free=(k,))
    env.mos.lidar[:], env.mos.scans = 0, []  # 라이다로도 모르는 칸 (전엔 물체가 가림)
    assert oracle(env) == LOOK_L  # 한 걸음 (차로 가운데로) 가면 놓치는 칸
    env.step(LOOK_L)
    assert oracle(env) == LEFT
    env = start(free=(k + 3,))  # 먼 칸 = 앞으로 가며 봄 (라이다로도 모를 때)
    env.mos.lidar[:], env.mos.scans = 0, []
    assert oracle(env) == FORWARD


def test_a_blind_approach_from_the_turn_in_place_pays_the_blind_cost():
    env = start(free=())  # 두 줄 다 참 (라이다로도 빈 칸 없음), 왼쪽 선은 거의 못 봄
    _, r, done, _, info = env.step(LEFT)  # 차로 끝까지 = 성공 (잡을 칸 없음)
    assert env.blind == 1 and done and info['ok']
    assert r < 0.0  # 성공 +1 에 감점 -1 (12-20: 전엔 돌아 들어올 땐 감점 없음)
