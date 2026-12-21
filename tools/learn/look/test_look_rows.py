"""tools/learn/look/test_look_rows.py - 그림에 있는 빈 칸 (카메라 선 또는 라이다) 과 U 턴 통로 시험

역할: - 라이다로 본 빈 칸 (look_rows.lidar_free, 주행 lot_look.RowLook 'free' 와 같은 규칙): 입구 쪽 절반에
        빛이 지나감 + 칸 안 물체 점 없음 + 네 모서리가 한 스캔의 거리 안. 카메라가 선을 못 봐도 그림에 있는 칸
      - U 턴 묻는 자리 (v28 아래 차로 옆 0.51, 차로 x 0): 줄 뒤 벽이 들어온 길을 막지 않고 (look_turn.open_way),
        카메라로 P 줄 선을 덜 봐도 라이다로 본 P1 로 다가감 (12-20 r07: 정답이 직진이었음)
      - 후진 끝 여유 = 판단 한 걸음 = 주행 lot_brain.ASK_STEP 과 같은 값
실행: cd tools/learn/look && python3 -m pytest -q test_look_rows.py
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 자세
from look_env import RIGHT, LookEnv  # 환경
from look_lidar import HIT, SWEPT  # 라이다 그림 값
from look_oracle import oracle  # 정답 판단
from look_rows import known, lidar_free  # 시험 대상
from look_scene import load_cfg  # 설정
from look_turn import ARC  # 꺾음 반경
from pinky_wall_parking_maneuver.lot_brain import ASK_STEP  # 주행 판단 한 걸음

CFG = load_cfg()
PAR = ['par', 0.62, 0.24, 3, 0.185, 0.13]


def blank(monkeypatch):
    """Return an env on a lane with one right row, its picture emptied and the
    camera blind (only the lidar picture counts).
    """
    env = LookEnv(
        {**CFG, 'presets': {'r': {'length': 1.45, 'back': 0.0, 'right': PAR}}}
    )
    env.reset(seed=0, options={'preset': 'r', 'turn': 0.0})
    env.lane.rows[-1].taken = ()
    env.mos.lidar[:], env.mos.scans = 0, [(0.5, 0.0)]
    monkeypatch.setattr(env.mos, 'seen_cells', lambda side: 0)
    return env, env.lane.rows[-1]


def paint(env, x, y, value):
    i, j, ok = env.mos.index(np.atleast_1d(x), np.atleast_1d(y))
    env.mos.lidar[i[ok], j[ok]] = value


def test_a_slot_swept_by_the_rays_is_known_without_the_camera(monkeypatch):
    env, row = blank(monkeypatch)
    assert known(env, -1) == []  # 빛이 안 지나감 = 못 봄
    x = row.slot_x(0) + row.pitch / 2
    paint(env, x, -(row.ent + row.depth / 4), SWEPT)  # 입구 쪽 절반
    assert known(env, -1) == [0]
    paint(env, x, -(row.ent + row.depth * 3 / 4), HIT)  # 칸 안 물체
    assert not lidar_free(env, row, 0)


def test_a_slot_out_of_every_scan_range_is_not_known(monkeypatch):
    env, row = blank(monkeypatch)
    paint(env, row.slot_x(0) + row.pitch / 2, -(row.ent + 0.02), SWEPT)
    env.mos.scans = [(row.slot_x(0) - CFG['object']['lidar_range'], 0.0)]
    assert not lidar_free(env, row, 0)


def test_the_u_turn_ask_approaches_p1_seen_by_the_lidar():
    env = LookEnv(CFG)
    free = {1: (), -1: range(7)}  # M 줄 다 참 (전엔 시드 운), P 줄 다 빔
    env.reset(seed=6, options={'preset': 'v28_lower', 'turn': 0.51, 'free': free})
    env.x = 0.0  # 시뮬 U 턴 묻는 자리
    env.open_way()
    env.see(env.x, env.y, -np.pi / 2)
    cut = env.x + ARC  # 들어온 길에 둘레 물체 없음
    assert all(o['box'][0] >= cut for o in env.lane.scene.objects if o.get('extra'))
    assert env.mos.seen_cells(-1) < CFG['oracle']['seen_cells']  # 카메라는 덜 봄
    assert 0 in known(env, -1) and env.catch(-1, env.arrive()) == 0
    assert oracle(env) == RIGHT


def test_the_back_up_margin_is_the_drive_decision_step():
    assert ASK_STEP == CFG['drive']['step']
