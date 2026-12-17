"""tools/learn/look/test_look_env.py - "선을 보고 다가갈 쪽 고르기" 빠른 환경과 정답·비교 판단 시험

역할: - 관측 꼴 (그림 3 장 + vec 6), 같은 seed 는 같은 차로
      - 다가가기: 빈 칸이 있는 줄이면 그 쪽의 빈 칸에만 주차 (붙은 자리보다 lead 넘게 앞에서 시작하는 첫 칸),
        줄이 없는 쪽은 헛걸음으로 세고 차로 가운데로 돌아와 이어 감, 다 찬 줄은 줄 끝까지 간 뒤 이어 감
      - 차로 끝: 잡을 수 있던 빈 칸이 없으면 성공, 있었으면 실패. 출발 자리에서는 더 못 물러남
      - 정답 판단 (oracle): 줄의 선을 보기 전에는 그쪽으로 안 움직이고, 처음 보는 차로들에서 모두 성공
      - 정해진 순서 (Fixed): 본 것과 상관없이 왼쪽부터 -> 줄이 없는 쪽으로도 가서 헛걸음이 생기고 정답 판단보다
        오래 걸림 (비교 기준)
실행: cd ~/pinky_wall_parking && python3 -m pytest -q tools/learn/look/test_look_env.py
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 평균
from look_env import FORWARD, LEFT, REVERSE, RIGHT, LookEnv  # 시험 대상
from look_oracle import Fixed, oracle, run  # 정답 판단, 비교 기준
from look_scene import load_cfg  # 설정

CFG = load_cfg()
CFG['approach']['miss_p'] = 0.0  # 결과를 정해 두고 봄
PAR = ['par', 0.62, 0.24, 3, 0.185, 0.13]
ENV = LookEnv({**CFG, 'presets': {'right': {'length': 1.45, 'right': PAR}}})


def lane(taken, seed=0):
    obs, _ = ENV.reset(seed=seed, options={'preset': 'right'})
    row = ENV.lane.rows[-1]
    row.taken = tuple(taken)
    return row


def test_the_observation_is_three_pictures_and_six_numbers():
    obs, _ = ENV.reset(seed=3)
    assert obs['map'].shape == (3, 96, 200) and obs['map'].dtype == np.uint8
    assert obs['vec'].shape == (6,)
    again, _ = ENV.reset(seed=3)
    assert np.array_equal(obs['map'], again['map'])


def test_an_approach_parks_in_the_first_free_slot_far_enough_ahead():
    row = lane([0])
    *_, done, _, info = ENV.step(RIGHT)
    assert done and info['ok'] and info['result'] == 'PARKED'
    assert (info['side'], info['slot']) == (-1, 1)
    assert row.slot_x(1) >= ENV.far + ENV.lane.lead


def test_an_approach_to_a_side_without_a_row_is_wasted():
    lane([])
    _, r, done, _, info = ENV.step(LEFT)
    assert not done and info == {'found': False}
    assert (ENV.wasted, ENV.tried[1]) == (1, 1) and ENV.x > 0.0
    assert ENV.blind == 1  # 선을 못 본 쪽으로 다가감
    cost = CFG['reward']['time_per_s'] * CFG['lane']['length'][1] / CFG['drive']['v']
    assert r == cost < 0.0  # 감점 = 가장 긴 차로를 달리는 시간만큼


def test_a_full_row_is_driven_to_its_end_then_the_lane_goes_on():
    row = lane([0, 1, 2])
    _, _, done, _, info = ENV.step(RIGHT)
    assert not done and info == {'found': True} and ENV.wasted == 0
    assert abs(ENV.x - row.x1) < 1e-9
    while not done:
        _, r, done, _, info = ENV.step(FORWARD)
    assert info['ok'] and info['result'] == 'EXIT' and r > 0  # 잡을 빈 칸이 없었음


def test_leaving_the_lane_past_a_free_slot_fails():
    lane([0])
    done = False
    while not done:
        _, r, done, _, info = ENV.step(FORWARD)
    assert info['result'] == 'EXIT' and not info['ok'] and r < 0


def test_the_robot_cannot_back_behind_its_start():
    lane([])
    _, r, done, _, _ = ENV.step(REVERSE)
    assert r == CFG['reward']['bad_action'] and ENV.x == 0.0 and not done
    ENV.step(FORWARD)
    ENV.step(REVERSE)
    assert ENV.x == 0.0 and ENV.backs == 1
    step = CFG['drive']['step']
    assert np.allclose(ENV.obs()['vec'][3:], [0.0, step, step])  # 기억: 물러난 거리


def test_the_oracle_moves_to_a_side_only_after_its_lines_were_seen():
    env = LookEnv(CFG)
    for seed in range(40):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            a = oracle(env)
            if a in (LEFT, RIGHT):
                side = 1 if a == LEFT else -1
                assert env.mos.seen_cells(side) >= CFG['oracle']['seen_cells']
            _, _, done, _, info = env.step(a)
        assert info['ok'] and info['blind'] == 0, (seed, info)


def test_the_fixed_order_wastes_approaches_and_takes_longer():
    env, fixed = LookEnv(CFG), Fixed()

    def act(e):
        if e.steps == 0:
            fixed.reset()
        return fixed.act(e)

    seeds = range(1000, 1060)
    a = [run(env, oracle, s)[0] for s in seeds]
    b = [run(env, act, s)[0] for s in seeds]
    assert np.mean([i['wasted'] for i in b]) > np.mean([i['wasted'] for i in a]) + 0.3
    assert np.mean([i['time'] for i in b]) > np.mean([i['time'] for i in a])
    assert np.mean([i['ok'] for i in b]) < 0.95 < np.mean([i['ok'] for i in a])
    assert sum(i['blind'] for i in b) > 0 == sum(i['blind'] for i in a)
