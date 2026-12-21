"""src/pinky_wall_parking_maneuver/test/test_lot_brain_look.py - 모델 행동 "보기" (lot_brain_look) 시험

역할: U 턴 마지막 구간 자리 (모델에게 묻는 곳, test_lot_brain_turn 과 같은 주행) 에서
      - 왼쪽 보기 = 제자리 (v 0) 에서 왼쪽으로 30 / 60 / 90 도 들른 뒤 처음 방향으로 돌아옴, 가장 빠른 돌기 =
        탐색 속도 / 최소 회전 반경. 끝에 brain_look_end, 다시 답을 기다림 (U 턴 질문 그대로)
      - 반대쪽은 됨, 같은 자리 같은 쪽 다시 보기 = 못 함 (기록만, U 턴에선 차로 가운데로)
      - 도는 원 안에 라이다 점 (spin_room <= 0) 또는 여유를 모름 = 못 함
실행: cd ~/pinky_wall_parking && python3 -m pytest -q src/pinky_wall_parking_maneuver/test/test_lot_brain_look.py
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math  # 각

# --- 외부 라이브러리 ---------------------------------------------------------------
from lot_drive_helpers import DT, run  # 주행

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.lot_brain_look import SHOTS, SWEEP  # 보기 각
from pinky_wall_parking_maneuver.lot_brain_row import WAIT  # 기다림 한도
from test_lot_brain_turn import LOT, at_turn, events  # U 턴 질문까지 주행


def look(d, odom, a, room=0.2):
    """Answer look a (4 left, 5 right) with spin room room (m); drive until the
    look ends (or the wait for an answer after a look that could not start).
    Return (headings turned from the start (rad), commands, odom).
    """
    d.spin_room = None if room is None else (lambda o: room)
    d.brain_in({'lane': 'TO_EXIT', 'x': 0.0, 'a': a, 'p': [], 't': d.t})
    done = len(events(d, 'brain_look_end'))
    _, cmds, end = run(
        d,
        odom,
        LOT.start,
        ('TO_EXIT',),
        t=d.t,
        t_max=4 * SWEEP * d.cp.turn_radius / d.cruise if room else WAIT - 0.5,
        until=lambda d: len(events(d, 'brain_look_end')) > done,
    )
    turned = [DT * sum(w for _, w in cmds[:k]) for k in range(len(cmds) + 1)]
    return turned, cmds, end


def test_look_left_turns_in_place_and_back_then_asks_again():
    d, odom = at_turn({'M': {'M2': 'free'}})
    a0 = odom[2]
    turned, cmds, end = look(d, odom, 4)
    assert events(d, 'brain')[-1]['did'] == 'look'
    assert events(d, 'brain_look')[-1]['side'] == 'left'
    assert events(d, 'brain_look_end') and d.spin is None
    assert all(v == 0.0 for v, _ in cmds)  # 제자리
    w_max = d.cruise / d.cp.turn_radius
    assert max(abs(w) for _, w in cmds) <= w_max + 1e-9
    assert max(w for _, w in cmds) > 0.9 * w_max  # 왼쪽으로 돎
    assert end[:2] == odom[:2] and abs(end[2] - a0) < math.radians(1.5)  # 되돌아옴
    assert abs(max(turned) - SWEEP) < math.radians(1.5) and min(turned) > -0.01
    stops = [k for k in range(1, len(cmds)) if cmds[k - 1][1] > 0 >= cmds[k][1]]
    assert len(stops) == 1  # 90 도에서만 방향 바꿈 (30·60 도는 들르며 지나감)
    assert SHOTS == 3 and len(events(d, 'brain_look')) == 1
    assert d.brain_wait is not None and d.uturn_q is not None  # 다시 물음


def test_other_side_can_same_side_again_cannot():
    d, odom = at_turn({'M': {'M2': 'free'}})
    _, _, odom = look(d, odom, 4)
    _, _, odom = look(d, odom, 5)
    assert events(d, 'brain')[-1]['did'] == 'look' and d.uturn_q is not None
    look(d, odom, 4)
    assert events(d, 'brain')[-1]['did'] == 'cannot'
    assert events(d, 'brain')[-1]['looked_here']


def test_no_room_or_unknown_room_cannot():
    for room in (0.0, None):
        d, odom = at_turn({'M': {'M2': 'free'}})
        look(d, odom, 4, room)
        assert events(d, 'brain')[-1]['did'] == 'cannot' and not events(d, 'brain_look')
        assert events(d, 'brain_turn_on')[-1]['why'] == 'cannot'  # 차로 가운데로
