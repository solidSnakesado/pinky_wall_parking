"""tools/learn/look/test_look_around.py - 실제 스캔 같은 라이다 점, 차로 둘레의 세워진 것, 차로 앞 출발 시험

역할: 12-18 시뮬 녹화 확인에서 드러난 차이를 학습 장면에 넣은 것을 확인한다.
      - 라이다: 광선은 가장 먼저 닿는 면에만 찍힌다 (뒤에 가려진 물체·거리 밖 물체는 없음), 둥근 물체는 호로 찍힌다
      - 둘레: 벽·기둥·뒤쪽 줄·상자가 여러 회차에 걸쳐 모두 나오되, 달리는 차로와 빈 칸 가운데는 덮지 않는다
        (빈 칸은 라이다에 빈 틈으로 남아야 함)
      - 출발: 차로 시작보다 뒤에서 출발하고 그 뒤로는 못 물러난다. 회차마다 실물·시뮬 카메라 시야가 섞인다
실행: cd ~/pinky_wall_parking && python3 -m pytest -q tools/learn/look/test_look_around.py
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 배열
from look_env import REVERSE, LookEnv  # 환경
from look_lidar import cast  # 광선 쏘기
from look_scene import load_cfg, sample_lane  # 장면

CFG = load_cfg()
OC = CFG['object']


def test_a_ray_stops_at_the_first_face_within_the_range():
    near = {'box': (0.5, 0.6, -0.1, 0.1)}
    hidden = {'box': (0.8, 0.9, -0.05, 0.05)}  # near 뒤에 가려짐
    far = {'box': (-3.0, -2.9, -1.0, 1.0)}  # 거리 밖
    pts = cast([near, hidden, far], 0.0, 0.0, OC)
    assert len(pts) and np.allclose(pts[:, 0], 0.5) and np.all(abs(pts[:, 1]) <= 0.1)


def test_a_round_object_is_hit_on_an_arc():
    pts = cast([{'box': (0.4, 0.6, -0.1, 0.1), 'round': True}], 0.0, 0.0, OC)
    r = np.hypot(pts[:, 0] - 0.5, pts[:, 1])
    assert len(pts) > 5 and np.allclose(r, 0.1) and np.isclose(pts[:, 0].min(), 0.4)
    small = {'box': (0.4, 0.6, -0.1, 0.1), 'scan': (0.45, 0.55, -0.05, 0.05)}
    pts = cast([small], 0.0, 0.0, OC)  # 라이다에는 몸보다 작은 부분만 찍힘
    assert np.allclose(pts[:, 0], 0.45) and np.all(abs(pts[:, 1]) <= 0.05)


def test_things_around_the_lane_leave_the_lane_and_the_free_slots_open():
    rng, kinds, clear = np.random.default_rng(0), set(), CFG['row']['entrance'][0]
    for _ in range(300):
        lane = sample_lane(rng, CFG)
        extra = [o['box'] for o in lane.scene.objects if 'extra' in o]
        kinds |= {'wall' for b in extra if b[1] - b[0] > lane.length}
        kinds |= {'end' for b in extra if b[3] - b[2] > 1.0}
        kinds |= {'small' for b in extra if max(b[1] - b[0], b[3] - b[2]) <= 0.4}
        for x0, x1, y0, y1 in extra:
            on_lane = x1 > lane.start and x0 < lane.length
            assert not (on_lane and y0 < clear and y1 > -clear)  # 차로는 비어 있음
            for r in filter(None, lane.rows.values()):
                y = r.side * (r.ent + r.depth / 2)
                for k in r.free():  # 빈 칸 가운데는 안 덮음
                    x = r.slot_x(k) + r.pitch / 2
                    assert not (x0 < x < x1 and y0 < y < y1)
    assert kinds == {'wall', 'end', 'small'}


def test_the_robot_starts_before_the_lane_and_cannot_back_behind_it():
    env, files = LookEnv(CFG), set()
    for seed in range(12):
        obs, _ = env.reset(seed=seed)
        files.add(env.views.index(env.view))
        back = CFG['lane']['back']
        assert -back[1] <= env.x == env.lane.start <= -back[0] and obs['vec'][3] == 0.0
        _, r, *_ = env.step(REVERSE)
        step = CFG['drive']['step']  # 못 물러남: 감점 + 한 걸음 직진
        assert r == CFG['reward']['bad_action'] and env.x == env.lane.start + step
    assert files == {0, 1}  # 실물 카메라, 시뮬 카메라 시야 둘 다
