"""tools/learn/look/test_look_scene.py - 무작위 차로 장면과 이어 붙인 바닥 그림 시험

역할: - 장면: 쪽마다 줄 없음·평행·직각이 모두 나오고 (외우기 방지), 평행 줄은 차로 선·연석 선, 직각 줄은 나눔
        선을 가진다. 찬 칸마다 물체가 그 칸 안에 놓인다. 고정 배치 (presets) 는 줄 모양 그대로.
        row.to_end 차로는 줄마다 차로 끝 너머까지 이어진다 (12-21 아래 차로: 줄을 다 찾으면 바로 차로 끝).
      - 그림: 카메라 시야는 가까울수록 좁다 (실물 카메라: 0.36 m 앞 옆 반폭 약 0.18). 칸 경계에 걸친 선도
        사라지지 않는다. 차로 가운데에서 옆 0.185 의 차로 선은 출발 자리에서 이미 보이고 (0.36 m 보다 먼 앞),
        멀리서 본 칸은 다가가면 더 가까이서 본 값으로 바뀐다. 물체 뒤 바닥의 선은 "본 선 칸" 에 안 든다.
실행: cd ~/pinky_wall_parking && python3 -m pytest -q tools/learn/look/test_look_scene.py
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 배열
from look_scene import REPO, load_cfg, sample_lane  # 장면
from look_view import Mosaic, View, shape  # 바닥 그림

CFG = load_cfg()
VIEW = View(f'{REPO}/{CFG["camera_file"]}', CFG['grid'])


def lanes(n, preset=None, seed=0):
    rng = np.random.default_rng(seed)
    return [sample_lane(rng, CFG, preset) for _ in range(n)]


def test_every_side_draws_no_row_parallel_and_perpendicular_rows():
    kinds = {s: set() for s in (1, -1)}
    for lane in lanes(200):
        for s, r in lane.rows.items():
            kinds[s].add(r.kind if r else None)
    assert kinds[1] == kinds[-1] == {None, 'par', 'perp'}


def test_some_lanes_have_rows_up_to_the_lane_end():
    te, near = CFG['row']['to_end'], []
    for lane in lanes(400, seed=3):
        rows = [r for r in lane.rows.values() if r]
        near.append(bool(rows) and all(r.x1 >= lane.length for r in rows))  # 끝 넘음
    assert np.mean(near) > te['p'] * 0.8  # 그 차로는 모두 끝까지 (줄 없는 차로는 빠짐)


def test_row_lines_and_objects_follow_the_row():
    for lane in lanes(100):
        boxes = [o['box'] for o in lane.scene.objects if 'extra' not in o]
        assert len(boxes) == sum(len(r.taken) for r in lane.rows.values() if r)
        for r in filter(None, lane.rows.values()):
            along = [ln for ln in r.lines if ln[0][1] == ln[1][1]]  # 차로와 나란한 선
            ends = {round(r.slot_x(k) + d, 6) for k in range(r.n) for d in (0, r.pitch)}
            assert len(r.lines) - len(along) == len(ends)  # 나눔 선 (기둥 틈 양쪽 둘)
            assert len(along) == 2 if r.kind == 'par' else len(along) <= 2
            assert all(abs(ln[0][1]) >= r.ent - 1e-9 for ln in r.lines)
        for x0, x1, y0, y1 in boxes:  # 물체는 어느 줄의 찬 칸 안
            assert any(
                r and r.x0 <= x0 and x1 <= r.x1 and r.ent <= min(abs(y0), abs(y1))
                for r in lane.rows.values()
            )


def test_a_preset_keeps_the_row_shape():
    for lane in lanes(20, 'v28_upper'):
        left, right = lane.rows[1], lane.rows[-1]
        assert (left.kind, left.n, left.ent) == ('perp', 7, 0.175)
        assert (right.kind, right.n, right.x0, right.ent) == ('par', 3, 0.62, 0.185)
        assert lane.length == 1.45


def test_the_view_is_narrow_near_and_wide_far():
    def half(d):
        return np.abs(VIEW.dy[np.abs(VIEW.dx - d) < CFG['grid']['cell']]).max()

    assert 0.16 < half(0.36) < 0.20  # 실물 카메라 계산 0.183
    assert half(0.20) < half(0.36) < half(0.69)


def one_row(side_spec, taken=()):
    cfg = {**CFG, 'presets': {'t': {'length': 1.5, 'back': 0.0, **side_spec}}}
    cfg = {**cfg, 'lane': {**CFG['lane'], 'arrows': [0, 0], 'lateral': [0.0, 0.0]}}
    lane = sample_lane(np.random.default_rng(1), cfg, 't')
    for r in filter(None, lane.rows.values()):
        r.taken = tuple(taken)
    lane.scene.objects = [o for o in lane.scene.objects if taken and 'extra' not in o]
    return lane, Mosaic(VIEW, lane, cfg, np.random.default_rng(2))


def test_a_lane_line_beside_the_lane_is_seen_only_far_ahead():
    lane, mos = one_row({'right': ['par', 0.0, 0.24, 3, 0.185, 0.13]})
    assert mos.seen_cells(-1) == 0
    mos.look(0.0, 0.0)
    assert mos.seen_cells(-1) > 15  # 차로 가운데에서 0.36 m 보다 먼 앞의 차로 선
    ys = mos.Y[mos.masks[-1] & mos.clear]
    xs = mos.X[mos.masks[-1] & mos.clear]
    assert xs.min() > 0.33 and np.all(ys < -0.17)


def test_lines_on_cell_borders_do_not_vanish():
    lane, mos = one_row({'left': ['perp', 0.35, 0.15, 4, 0.23, 0.18]})
    assert mos.masks[1].sum() > 4 * 15  # 나눔 선 다섯 개 x 깊이 0.18


def test_a_cell_seen_again_from_nearer_is_redrawn():
    lane, mos = one_row({'left': ['perp', 0.5, 0.15, 4, 0.15, 0.18]})
    mos.look(0.0, 0.0)
    far = mos.best.copy()
    mos.look(0.2, 0.0)
    both = np.isfinite(far) & (mos.best < far)
    assert both.any() and np.all(mos.best <= far)
    assert mos.window(0.2).shape == shape(CFG)


def test_lines_behind_an_object_are_not_counted_as_seen():
    spec = {'left': ['perp', 0.4, 0.15, 3, 0.15, 0.18]}
    _, free = one_row(spec)
    lane, full = one_row(spec)
    r = lane.rows[1]  # 세 칸을 꽉 채운 높은 상자 하나
    box = (r.x0, r.x1, r.ent + 0.01, r.ent + r.depth)
    lane.scene.objects = [{'box': box, 'gray': 200.0, 'h': 0.2, 'mortar': None}]
    for mos in (free, full):
        for x in (0.0, 0.1, 0.2):
            mos.look(x, 0.0)
            mos.scan(x, 0.0)
    assert full.seen_cells(1) < free.seen_cells(1)
    assert full.lidar.any() and not free.lidar.any()
