"""tools/learn/look/test_look_map.py - 지도에서 읽은 v28 줄 (look_map) 단위 시험

역할: - 위 차로 (ENTER): 왼쪽 직각 N (첫 칸 -0.01, 기둥 틈 뒤 N4 0.50), 오른쪽 평행 A·B·C (0.62, 0.24)
      - 아래 차로 (TO_EXIT): 양쪽 직각 M·P (첫 칸 0.36, 기둥 틈 뒤 1.02), 입구 0.23 / 0.15
      - preset v28_lower 의 합성 차로가 그 자리를 그대로 씀
      - U 턴 묻는 자리 (차로 x 0, 붙는 자리 0.26) 에서 P1 만 비면 P1 을 잡음 (12-20 simdata5 r07: 손 복사 값
        0.35 로는 못 잡아 정답이 직진)
실행: cd tools/learn/look && python3 -m pytest -q test_look_map.py
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import os  # 경로

import pytest  # 비교
from look_env import LookEnv  # 환경
from look_map import map_rows  # 시험 대상
from look_scene import REPO, load_cfg  # 설정

CFG = load_cfg()
LOT = os.path.join(REPO, CFG['lot_map'])


def test_upper_lane_rows_come_from_the_map():
    rows = map_rows(LOT, 'ENTER')
    kind, starts, pitch, n, ent, depth = rows[1]
    assert (kind, n) == ('perp', 7)
    assert starts[0] == pytest.approx(-0.01) and starts[3] == pytest.approx(0.50)
    assert (pitch, ent, depth) == pytest.approx((0.15, 0.175, 0.18))
    kind, starts, pitch, n, ent, depth = rows[-1]
    assert (kind, n) == ('par', 3)
    assert starts == pytest.approx([0.62, 0.86, 1.10])
    assert (pitch, ent, depth) == pytest.approx((0.24, 0.185, 0.13))


def test_lower_lane_rows_keep_the_pillar_gap():
    rows = map_rows(LOT, 'TO_EXIT')
    for side, ent in ((1, 0.23), (-1, 0.15)):
        kind, starts, _, n, e, _ = rows[side]
        assert (kind, n) == ('perp', 7) and e == pytest.approx(ent)
        assert starts[0] == pytest.approx(0.36) and starts[4] == pytest.approx(1.02)


def test_the_preset_lane_uses_the_map_rows():
    env = LookEnv(CFG)
    env.reset(seed=0, options={'preset': 'v28_lower'})
    row = env.lane.rows[-1]
    assert [row.slot_x(k) for k in range(row.n)] == map_rows(LOT, 'TO_EXIT')[-1][1]
    assert row.x1 == pytest.approx(1.47)


def test_the_u_turn_ask_catches_p1():
    env = LookEnv(CFG)
    env.reset(seed=0, options={'preset': 'v28_lower', 'turn': 0.51})
    env.x, env.turn = 0.0, 1
    env.lane.rows[-1].taken = tuple(range(1, 7))  # P1 만 빔
    assert env.arrive() == pytest.approx(0.26)
    assert env.catch(-1, env.arrive()) == 0
    env.x = 0.0004  # 녹화 자세 잔차 (simdata6 r07): 경로 점 간격보다 작으면 같은 답
    assert env.catch(-1, env.arrive()) == 0
