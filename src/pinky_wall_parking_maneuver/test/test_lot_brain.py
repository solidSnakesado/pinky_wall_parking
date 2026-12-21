"""src/pinky_wall_parking_maneuver/test/test_lot_brain.py - 모델이 줄 고르기 (lot_brain) 단위 시험

역할: 차로 가운데 주행 (lot_center) 에 use_brain 을 켜고 가짜 모델이 5 cm 마다 선택을 보낼 때
      - 늘 직진 -> 줄에 안 붙고 차로 끝 (규칙의 다 참과 같은 끝)
      - 오른쪽 (위 차로의 평행 줄) -> 평행 줄로 붙음 (rule 'model right'), 칸 = 아직 닿는 첫 칸
        (12-19: 탐색 선에 곧바로 붙어 닿는 칸, lot_reach.join_reach; 직각 N 도 같음)
      - 왼쪽 + 직각 줄 N 이 있음 -> N 으로 붙음 (12-18 WSL 첫 시험: 직각 줄에서 멈춤)
      - 왼쪽인데 그쪽 줄 없음 (rows 에 N 없음) -> 'cannot' 기록만, 계속 달림
      - 후진 -> 지나친 빈 칸 중 가장 가까운 C 에 다시 닿는 자리까지 곧게 후진, 그 뒤 차로 끝까지 다시 달림;
        후진 끝 자리에서 바로 오른쪽이면 C 로 붙음 (모델 노드는 후진 끝에 바로 한 번 고름)
      - 판단 구간 (lane_after) 앞으로는 후진 안 함 ('cannot', zone False; 학습 환경 출발 자리 한도와 같음)
      - 다른 차로 상태 선택, 오래된 선택, 후진 중 선택은 버림
실행: cd ~/pinky_wall_parking && python3 -m pytest -q src/pinky_wall_parking_maneuver/test/test_lot_brain.py
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
from lot_drive_helpers import LEAD, MAP, ODOM0, run  # 지도, odom, 주행
from pinky_wall_parking_maneuver.lot_drive import LotDrive  # 시험 대상
from pinky_wall_parking_maneuver.lot_look import slot_boxes  # 칸 자리
from pinky_wall_parking_maneuver.lot_map import load_lot  # 지도

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_vision.line_slot import LineParams  # 카메라 바닥 그림 시작

OPEN = 2.0  # 가짜 라이다: 뒤로 2 m 비었다고 침
NEAR = LineParams().near  # 곧바로 붙을 때 칸 앞 선까지 최소 (lot_reach.join_reach)
LOT = load_lot(
    MAP, back=0.4
)  # 입구 밖 0.4 m 출발 (x 2.10), 위 차로는 -x 쪽, 오른쪽 = PAR
STEP = 0.05  # 가짜 모델이 고르는 간격 (m, look.yaml drive.step)


def ride(model, lane='ENTER', late=0.0, rows=('PAR', 'P', 'M'), after=None):
    """Drive the entry lane with all slots free; model(x) = action at map x (every
    STEP of lane), lane / late = the pick's lane state / age (s), after = map x where
    the decision zone starts (lane_after). Return the drive.
    """
    d = LotDrive(LOT, 'front', 0.49, rows=rows)
    d.use_center(lambda n, y: {s: 'free' for s, _ in slot_boxes(LOT, n, y)}, 0.01, LEAD)
    d.use_brain(0.8, lambda odom: OPEN, NEAR)
    assert d.begin(ODOM0, 0.0)
    if after is not None:
        d.lane_after = (after, *d.to_map(ODOM0)[1:])
    top = [
        None,
        0,
    ]  # 마지막으로 고른 x, 본 후진 끝 수 (모델 노드처럼: 한 걸음 갈 때 + 후진 끝)

    def pick(d):
        x, ends = (d.pose or [None])[0], len(events(d, 'brain_resume'))
        if (
            d.state == 'ENTER'
            and x is not None
            and (top[0] is None or x <= top[0] - STEP or ends > top[1])
        ):
            top[:] = [x, ends]
            a = model(x)
            d.brain_in({'lane': lane, 'x': x, 'a': a, 'p': [0.25] * 4, 't': d.t - late})
        return d.lane is None

    run(d, ODOM0, LOT.start, ('ENTER',), t_max=400.0, until=pick)
    return d


def events(d, name):
    return [r for r in d.records if r['event'] == name]


def test_always_forward_ends_the_lane_without_a_row():
    d = ride(lambda x: 0)
    assert not events(d, 'row_pick') and not events(d, 'brain')
    assert d.state in ('PAR_FULL', 'UTURN')  # 차로 끝: 첫 꺾음 화살표 쪽 U 턴


def test_right_joins_the_parallel_row_at_the_first_reachable_slot():
    # x 1.6: 곧바로 붙으면 A 앞 0.17 (규칙 reach 는 lead_min 때문에 B), x 1.5: A 는 NEAR 안
    for start, slot in ((2.0, 'A'), (1.6, 'A'), (1.5, 'B')):
        d = ride(lambda x, start=start: 2 if x < start else 0)
        pick = events(d, 'row_pick')[0]['decision']
        assert pick['choice'] == 'PAR' and pick['rule'] == 'center: model right'
        note = events(d, 'brain')[0]
        assert note['choice'] == 'right' and note['did'] == f'row PAR slot {slot}'


def test_left_joins_the_perpendicular_row_straight_onto_its_search_line():
    # x 1.3: 규칙 reach 로는 N 에 닿는 칸 없음 (cannot), 곧바로 붙으면 N1 앞에 올라섬
    d = ride(lambda x: 1 if x < 1.3 else 0, rows=('N', 'PAR', 'P', 'M'))
    assert events(d, 'brain')[0]['did'] == 'row N slot N1'
    assert events(d, 'row_pick')[0]['decision']['choice'] == 'N'


def test_left_without_a_left_row_is_only_recorded():
    d = ride(lambda x: 1 if 1.8 < x < 1.9 else 0)
    assert {r['did'] for r in events(d, 'brain')} == {'cannot'}
    assert not events(d, 'row_pick') and d.state in ('PAR_FULL', 'UTURN')


def once_back(after):
    """Return a fake model: back once when past x 0.85 (C passed at 1.28), then after."""
    went = []

    def model(x):
        if x < 0.85 and not went:
            went.append(x)
            return 3
        return after if went else 0

    return model


def test_back_returns_to_a_passed_free_slot_then_drives_on():
    d = ride(once_back(0))
    back = events(d, 'brain_back')
    assert len(back) == 1 and 0.0 < back[0]['length'] <= 0.8
    assert events(d, 'brain')[0]['did'].startswith('back ')
    assert events(d, 'brain_resume')  # 후진 뒤 차로 끝까지 다시
    assert not events(d, 'row_pick') and d.state in ('PAR_FULL', 'UTURN')


def test_back_then_right_parks_the_passed_slot():
    d = ride(once_back(2))
    note = [r['did'] for r in events(d, 'brain')]
    # 후진 = 다가가기와 같은 닿음 (join_reach, 학습 환경 back_spot 과 같음) = 가장 가까운 C
    assert note[0].startswith('back ') and note[1] == 'row PAR slot C'
    assert events(d, 'row_pick')[0]['decision']['rule'] == 'center: model right'


def test_left_joins_the_perpendicular_row():  # 12-18 WSL: 직각 줄 N 에서 KeyError
    d = ride(lambda x: 1 if x < 2.0 else 0, rows=('N', 'PAR', 'P', 'M'))
    pick = events(d, 'row_pick')[0]['decision']
    assert pick['choice'] == 'N' and pick['rule'] == 'center: model left'


def test_picks_of_another_lane_or_too_old_are_ignored():
    for d in (ride(lambda x: 2, lane='TO_EXIT'), ride(lambda x: 2, late=2.0)):
        assert not events(d, 'brain') and not events(d, 'row_pick')


def test_back_stays_inside_the_decision_zone():
    d = ride(once_back(0), after=0.9)  # 후진 끝 (x 약 1.08) 이 판단 구간 앞
    note = events(d, 'brain')[0]
    assert note['did'] == 'cannot' and note['zone'] is False
    assert not events(d, 'brain_back')
