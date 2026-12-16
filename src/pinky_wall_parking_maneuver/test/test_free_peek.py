"""src/pinky_wall_parking_maneuver/test/test_free_peek.py - 좌우 엿보기로 칸 줄 찾기 단위 시험 (2a)

역할: 화살표 한 바퀴 (use_free) 에 엿보기 (use_peek) 를 켜고, 가짜 카메라가 장면 선을 보여 줄 때 차로마다
      칸 줄 종류·입구를 맞게 기록하는지 확인한다 (기록만, 주차 없음).
      가짜 카메라 = 앞 0.16~0.355 m, 옆 반폭이 실물 카메라 계산값 (0.16 m 앞 0.078, 0.355 m 앞 0.186) 사이로
      늘어나는 사다리꼴 안에 든 장면 선 부분 (1 cm 간격으로 잘라 이어진 토막), 끝마다 장면 선의 진짜 끝인지
      (사다리꼴에서 잘린 끝 = 아님, floor_lines 와 같은 뜻).
      - 한 장의 판단 (free_rows.row_marks): 직각 나눔 선 끝만 = 직각 줄 입구, 입구에 나란한 선 = 평행 줄,
        직각 줄 뒤 선은 무시, 지금 선 가까이 (화살표) 는 무시
      - 한 바퀴: 위 차로 왼쪽 N 직각 (입구 지도 y 0.96) + 오른쪽 평행 (차로 선 y 1.32), 아래 차로 왼쪽 M 직각
        (y 0.60) + 오른쪽 P 직각 (y 0.22). odom 밀림 없으면 입구 자리가 지도와 3 mm 안, 밀림 (한 바퀴 시험과
        같은 2 %, 0.001 rad/s) 이 있으면 2.5 cm 안 (마지막 화살표 뒤 밀림), 엿보기 뒤에도 네 화살표로 EXITED,
        위 차로는 옆으로 옮긴 채 끝난 엿보기가 U 턴 화살표 보이는 창 (x 0.594 부터) 앞에서 선에 돌아옴
      - 엿보기를 켜지 않으면 줄 기록 없음 (1 단계 그대로)
실행: cd ~/pinky_wall_parking && python3 -m pytest -q
        src/pinky_wall_parking_maneuver/test/test_free_peek.py
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math  # 각도

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 벡터
import test_lot_free as free_lap  # 밀림 값 바꾸기
import yaml  # 장면
from lot_drive_helpers import MAP  # 지도 파일

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.free_rows import row_marks  # 한 장 판단
from pinky_wall_parking_maneuver.pose_math import compose, relative  # 자세
from test_lot_free import ALL, LOT, events, lap, show  # 한 바퀴 흉내

OFFSET, GATE, TOL = 0.07, math.radians(45.0), 0.005  # 탐색 선 옆 거리, 짝 각, 허용
NEAR, FAR = 0.16, 0.355  # 가짜 카메라 앞 거리
UTURN_VIEW = 0.594  # 위 차로 U 턴 화살표가 다 보이기 시작하는 x (실물 카메라 계산)
WIDE = (0.078, 0.186)  # 가짜 카메라 옆 반폭 (NEAR, FAR 에서, 실물 카메라 계산)
SCENE = yaml.safe_load((MAP.parent / LOT.scene).read_text())
LINES = [
    (np.array(ln['p0'], float), np.array(ln['p1'], float))
    for ln in SCENE['lines']  # 화살표 선도 보임 (줄로 읽으면 안 됨)
]


def test_one_image_tells_the_row_kind_and_entrance():
    p, u = (0.0, 0.0), (1.0, 0.0)  # 지금 선 = x 축, 왼쪽 = +y
    perp = [((x, 0.2), (x, 0.38)) for x in (0.1, 0.25)] + [((0.0, 0.38), (0.4, 0.38))]
    par = [((0.0, -0.18), (0.4, -0.18)), ((0.2, -0.18), (0.2, -0.31))]
    arrow = [((0.0, 0.0), (0.12, 0.0)), ((0.12, 0.0), (0.1, 0.02))]
    marks = row_marks(perp + par + arrow, p, u, OFFSET, GATE, TOL)
    assert marks[1][0] == 'perp' and abs(marks[1][1] - 0.2) < 1e-9  # 뒤 선 무시
    assert marks[-1][0] == 'par' and abs(marks[-1][1] - 0.18) < 1e-9
    cut = [((0.3, 0.12), (0.3, 0.38), (False, True))]  # 가까운 끝이 화면 끝에서 잘림
    marks = row_marks(perp + cut, p, u, OFFSET, GATE, TOL)
    assert abs(marks[1][1] - 0.2) < 1e-9  # 잘린 끝 0.12 는 입구가 아님


def seen_parts(true):
    """Return the scene line parts (true frame) inside the fake camera view, with
    (end0, end1) = True where the part ends at the scene line's end (not the view).
    """
    out = []
    for a, b in LINES:
        n = max(2, int(np.linalg.norm(b - a) / 0.01) + 1)
        run = []
        for i, q in enumerate(np.linspace(a, b, n)):
            x, y, _ = relative(true, (*q, 0.0))
            half = WIDE[0] + (WIDE[1] - WIDE[0]) * (x - NEAR) / (FAR - NEAR)
            if NEAR <= x <= FAR and abs(y) <= half:
                run.append((i, (x, y)))
            elif run:
                out.append((run, n))
                run = []
        if run:
            out.append((run, n))
    return [
        (r[0][1], r[-1][1], (r[0][0] == 0, r[-1][0] == n - 1))
        for r, n in out
        if len(r) > 2
    ]


def line_camera(d, true, odom, t):
    show(d, true, odom, ALL)
    segs = [
        (compose(odom, (*a, 0.0))[:2], compose(odom, (*b, 0.0))[:2], real)
        for a, b, real in seen_parts(true)
    ]
    d.see_lines(segs, odom)


def peek_lap():
    def cam(d, true, odom, t):
        if d.fpeek is None:
            d.use_peek(FAR, WIDE[1])
        line_camera(d, true, odom, t)

    return lap(None, cam)


WANT = {  # (상태, 쪽): (종류, 지도 입구 y)
    ('ENTER', 'left'): ('perp', 0.96),
    ('ENTER', 'right'): ('par', 1.32),
    ('TO_EXIT', 'left'): ('perp', 0.60),
    ('TO_EXIT', 'right'): ('perp', 0.22),
}


def check_lap(tol):
    d, _ = peek_lap()
    rows = {(r['state'], r['side']): r for r in events(d, 'free_row')}
    assert set(rows) == set(WANT), sorted(rows)  # 엿보지 않은 세로 구간엔 줄 기록 없음
    for key, (kind, y) in WANT.items():
        assert rows[key]['kind'] == kind, key
        assert abs(rows[key]['at'][1] - y) < tol, (key, rows[key]['at'])
    assert [r['arrow'] for r in events(d, 'free_arrow')] == list(ALL)
    assert d.state == 'EXITED' and not events(d, 'free_map')
    back = [r for r in events(d, 'peek_back') if r['state'] == 'ENTER']
    assert back and back[0]['goal'][0] > UTURN_VIEW, back  # 창 앞에서 선 위


def test_peeking_finds_both_rows_of_both_lanes(monkeypatch):
    monkeypatch.setattr(free_lap, 'SCALE', 1.0)  # odom 밀림 없음 = 본 선 그대로
    monkeypatch.setattr(free_lap, 'BIAS', 0.0)
    check_lap(0.003)


def test_peeking_with_odom_drift_keeps_the_rows_and_arrows():
    check_lap(0.025)  # 마지막 화살표 뒤 odom 밀림 (2 %, 0.001 rad/s) 만큼 어긋남


def test_without_the_peek_switch_no_row_is_noted():
    d, _ = lap(None, line_camera)
    assert not events(d, 'free_row') and not events(d, 'peek_start')
