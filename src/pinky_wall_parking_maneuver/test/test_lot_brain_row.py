"""src/pinky_wall_parking_maneuver/test/test_lot_brain_row.py - 모델이 고른 줄 끝에서 다시 묻기 시험

역할: (lot_brain_row) 모델이 왼쪽 N 을 골랐는데 N 이 다 차 탐색이 빈 칸 없이 끝났다고 칠 때 (탐색 노드 대신
      N 탐색 선 끝 자세로 옮기고 after_row)
      - 그 자리에서 차로 상태로 돌아와 brain_row_end 기록, 차로로 강제로 가지 않음 (답 기다림)
      - 후진 -> 오른쪽: 본 평행 줄의 C 에 다시 닿는 자리까지 곧게 후진한 뒤 평행 줄로 (12-18 사용자 의도).
        후진 거리는 그림 뒤쪽 폭이 아니라 라이다로 본 뒤쪽 빈 거리까지 (try4 자리에서 A 만 빔: 약 1 m),
        뒤에 벽이 가까우면 못 함. 후진을 시작한 틱에 U 턴 화살표가 확정돼도 후진 길은 그대로 (try7: 남은 차로를
        다시 내 후진이 전진으로 바뀜 -> 차로 끝에서 brain_resume 길 없음 FAIL)
      - 직진: 그 자리에서 차로 끝까지 전진 길 (brain_on) -> 차로 끝 U 턴. 길이 없으면 (차로 끝 가까이) 규칙대로
      - 모델이 답을 안 하면 WAIT 뒤 규칙대로 (U 턴)
실행: cd ~/pinky_wall_parking && python3 -m pytest -q src/pinky_wall_parking_maneuver/test/test_lot_brain_row.py
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 각도
from lot_drive_helpers import LEAD, MAP, ODOM0, run  # 지도, odom, 주행
from pinky_wall_parking_maneuver.free_geom import clear  # 곧게 갈 수 있는 거리
from pinky_wall_parking_maneuver.lot_brain_row import WAIT  # 기다림 한도
from pinky_wall_parking_maneuver.lot_drive import LotDrive  # 시험 대상
from pinky_wall_parking_maneuver.lot_look import slot_boxes  # 칸 자리
from pinky_wall_parking_maneuver.lot_map import load_lot  # 지도
from pinky_wall_parking_maneuver.obstacles import ObsParams  # 차체

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_vision.line_slot import LineParams  # 카메라 바닥 그림 시작

LOT = load_lot(MAP, back=0.4)
OP = ObsParams()
NEAR = LineParams().near  # 곧바로 붙을 때 칸 앞 선까지 최소 (lot_reach.join_reach)
N_END = (0.77, 0.96, np.pi)  # N 탐색 선 끝 (지도, v28 실물 "row end on the map" 자리)


def feeder(model):
    """Return run's until: a pick model(d) every 5 cm of lane and at each row end /
    back up end (as look_pick_node).
    """
    st = {'x': None, 'n': 0}

    def pick(d):
        if d.state not in ('ENTER', 'TO_EXIT') or d.pose is None:
            return False
        n = sum(r['event'] in ('brain_resume', 'brain_row_end') for r in d.records)
        if st['x'] is None or abs(d.pose[0] - st['x']) >= 0.05 or n > st['n']:
            st.update(x=d.pose[0], n=n)
            pick = {'lane': d.state, 'x': d.pose[0], 'a': model(d), 'p': [], 't': d.t}
            d.brain_in(pick)
        return False

    return pick


def at_n_end(after, at=N_END, taken=(), room=lambda odom: 2.0):
    """Pick left (N, all taken; also the slots taken) once, end the N search at at,
    then let after(d) pick (None = no answer); room = the fake lidar room behind
    (default 2 m open). Return the drive.
    """
    d = LotDrive(LOT, 'front', 0.49, rows=('N', 'PAR', 'P', 'M'))
    full = lambda n, s: n == 'N' or s in taken  # noqa: E731
    d.use_center(
        lambda n, y: {
            s: 'taken' if full(n, s) else 'free' for s, _ in slot_boxes(LOT, n, y)
        },
        0.01,
        LEAD,
    )
    d.use_brain(0.8, room, NEAR)
    assert d.begin(ODOM0, 0.0)
    run(d, ODOM0, LOT.start, ('ENTER',), t_max=60.0, until=feeder(lambda d: 1))
    assert d.state == 'PERP_SEARCH'
    end, d.t = d.to_odom(at), d.t + 30.0  # 탐색 노드가 N 탐색 선을 at 까지 몬 셈
    d.after_row('row end on the map', end)
    assert d.state == 'ENTER' and d.brain_wait is not None
    picks = feeder(after) if after else (lambda d: False)
    run(d, end, LOT.start, ('ENTER',), t=d.t, t_max=200.0, until=picks)
    return d


def events(d, *names):
    return [r for r in d.records if r['event'] in names]


def back_then_right(d):
    return 2 if events(d, 'brain_back') else 3


def test_back_then_right_goes_from_the_row_end_to_the_parallel_row_seen():
    d = at_n_end(back_then_right)
    assert events(d, 'brain_row_end') and events(d, 'brain_back')
    pick = events(d, 'row_pick')[-1]['decision']
    assert pick['choice'] == 'PAR' and pick['rule'] == 'center: model right'
    assert not events(d, 'brain_on')  # 차로로 먼저 돌아가지 않음


TRY4 = (0.5355, 1.0716, 3.2558)  # 12-18 try4 N 끝 (B 만 빔)
TRY7 = (0.5368, 1.0547, 3.1332)  # 12-19 try7 N 끝 (곧음: 남은 차로를 다시 낼 수 있음)


def test_back_goes_as_far_as_the_room_behind_to_a_slot_in_the_picture():
    # A 만 빔: 그림 뒤쪽 폭보다 김 (12-19 곧바로 붙기 뒤 try4 의 B 는 0.77 m = 폭 안)
    d = at_n_end(back_then_right, at=TRY4, taken=('B', 'C'))
    k = float(events(d, 'brain')[1]['did'].split()[1])
    assert d.back_window < k < 2.0 and d.state == 'PAR_SEARCH'
    assert events(d, 'row_pick')[-1]['decision']['choice'] == 'PAR'


def test_an_arrow_fix_while_backing_keeps_the_back_up():
    def fix_on_back(d):  # 후진 길이 난 틱 = uturn_0 확정 (lot_arrow_turn.turn_fix)
        if events(d, 'brain_back') and not d.done_turns:
            d.done_turns, d.replan = ('uturn_0',), 'uturn_0'
        return back_then_right(d)

    d = at_n_end(fix_on_back, at=TRY7, taken=('A', 'C'))
    assert d.state == 'PAR_SEARCH' and not events(d, 'fail')
    assert events(d, 'row_pick')[-1]['decision']['choice'] == 'PAR'


def test_a_wall_seen_behind_limits_the_back_up():
    def room(odom):  # 뒤 0.6 m 에 벽 (라이다 점 둘), 노드 back_room 과 같은 셈
        u = np.array([np.cos(odom[2]), np.sin(odom[2])])
        wall = np.asarray(odom[:2]) - 0.6 * u + np.outer([-0.01, 0.01], [-u[1], u[0]])
        return clear(wall, np.asarray(odom[:2]), -u, OP, -OP.body_x[0])

    d = at_n_end(back_then_right, at=TRY4, taken=('A', 'C'), room=room)
    assert events(d, 'brain')[1]['did'] == 'cannot' and not events(d, 'brain_back')


def test_forward_drives_on_from_the_row_end_to_the_lane_end():
    d = at_n_end(lambda d: 0, at=(1.30, 0.96, np.pi))  # 차로가 아직 남은 자리
    assert events(d, 'brain_on') and len(events(d, 'row_pick')) == 1
    assert d.state in ('PAR_FULL', 'PERP_FULL', 'UTURN')


def test_forward_near_the_lane_end_without_a_way_on_follows_the_rule():
    d = at_n_end(lambda d: 0)  # N 끝 (x 0.77): 차로 끝까지 옮겨 붙을 길 없음 -> U 턴
    assert not events(d, 'brain_on')
    assert 'no way on' in events(d, 'row_full')[0]['reason']


def test_no_answer_falls_back_to_the_rule():
    d = at_n_end(None)
    assert events(d, 'brain_timeout')[0]['wait'] == WAIT
    assert d.state in ('PERP_FULL', 'UTURN')
