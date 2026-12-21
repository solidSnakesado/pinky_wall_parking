"""src/pinky_wall_parking_maneuver/test/test_lot_brain_turn.py - U 턴 마지막 구간에서 모델에게 묻기 (lot_brain_turn) 시험

역할: 입구 차로를 늘 직진 (모델 답 없음) 으로 다 지나 U 턴할 때, 마지막 U 턴 구간을 계획하는 자리에서
      - 멈춰 출구 차로 상태 (TO_EXIT) 로 바꾸고 brain_turn 기록 (지도 자세 + odom), 답을 기다림
      - 왼쪽 (출구 차로 방향 기준 = M) + M2 빈 칸 -> M 탐색 선에 U 턴에서 바로 올라섬 (M2 앞 선 0.75 보다 앞)
      - 오른쪽 (P) + P1 빈 칸 -> P 탐색 선에 바로 (P1 앞 선 0.60 보다 앞) = 차로 위에서는 못 닿던 칸
      - 직진 / 후진 (못 함) / 답 없음 (WAIT) -> 차로 가운데 선으로 (모델 없을 때의 길)
      칸은 경로 계산으로 정해짐 (칸 이름을 코드에서 쓰지 않음; 시험만 v28 칸으로 확인).
실행: cd ~/pinky_wall_parking && python3 -m pytest -q src/pinky_wall_parking_maneuver/test/test_lot_brain_turn.py
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
from lot_drive_helpers import LEAD, MAP, ODOM0, run  # 지도, odom, 주행

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.lot_brain_row import WAIT  # 기다림 한도
from pinky_wall_parking_maneuver.lot_drive import LotDrive  # 시험 대상
from pinky_wall_parking_maneuver.lot_look import slot_boxes  # 칸 이름
from pinky_wall_parking_maneuver.lot_map import load_lot  # 지도
from pinky_wall_parking_vision.line_slot import LineParams  # 카메라 바닥 그림 시작

LOT = load_lot(MAP, back=0.4)  # 입구 밖 0.4 m 출발 (x 2.10)
ROWS = ('N', 'PAR', 'P', 'M')


def at_turn(states):
    """Drive the entry lane (no model answer) and the U-turn to the turn question;
    states {row: {slot: state}} of P / M, else taken. Return (drive, odom).
    """
    d = LotDrive(LOT, 'front', 0.49, rows=ROWS)

    def eye(name, yaw):
        base = {s: 'taken' for s, _ in slot_boxes(LOT, name, yaw)}
        return {**base, **states.get(name, {})}

    d.use_center(eye, 0.01, LEAD)
    d.use_brain(0.8, lambda odom: 2.0, LineParams().near)
    assert d.begin(ODOM0, 0.0)
    _, _, odom = run(d, ODOM0, LOT.start, ('ENTER', 'PAR_FULL', 'UTURN'), t_max=600.0)
    return d, odom


def answer(d, odom, a, wait=0.0):
    """Give the model answer a (None = none) after wait s; drive on. Return d."""
    t0 = d.t + wait
    if a is not None:
        d.brain_in({'lane': 'TO_EXIT', 'x': 0.0, 'a': a, 'p': [], 't': t0})
    run(d, odom, LOT.start, ('TO_EXIT',), t=t0, t_max=WAIT + 2.0)
    return d


def events(d, name):
    return [r for r in d.records if r['event'] == name]


def test_the_turn_stops_on_the_exit_lane_and_asks():
    d, _ = at_turn({'P': {'P1': 'free'}})
    turn = events(d, 'brain_turn')
    assert d.state == 'TO_EXIT' and len(turn) == 1 and d.brain_wait is not None
    assert len(turn[0]['map']) == 3 and len(turn[0]['odom']) == 3
    assert not events(d, 'row_pick')  # 규칙의 바로 붙기 (lower) 는 안 함


def test_left_joins_the_m_row_before_m2():
    d, odom = at_turn({'M': {'M2': 'free'}})
    answer(d, odom, 1)
    assert events(d, 'brain')[-1]['did'] == 'row M slot M2'
    assert d.calls[-1] == 'perp_search_M/start' and d.join[0] < 0.75


def test_right_joins_the_p_row_before_p1():
    d, odom = at_turn({'P': {'P1': 'free'}})
    answer(d, odom, 2)
    assert events(d, 'brain')[-1]['did'] == 'row P slot P1'
    assert d.calls[-1] == 'perp_search_P/start' and d.join[0] < 0.60


def test_forward_back_or_no_answer_take_the_lane_center():
    for a, why in ((0, 'forward'), (3, 'cannot'), (None, 'no answer')):
        d, odom = at_turn({'P': {'P1': 'free'}})
        answer(d, odom, a, wait=0.0)
        assert events(d, 'brain_turn_on')[-1]['why'] == why
        assert d.lane == ['P', 'M'] and d.uturn_q is None
