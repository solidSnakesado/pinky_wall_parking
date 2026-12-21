"""tools/learn/look/test_look_lead.py - 칸 잡는 앞 거리 재기 (look_lead) 시험

역할: 가짜 주행 기록 + 참 자세 (P 줄 탐색 선 x 0.55 에 올라서 1.0 까지, P2 에 주차, P1·P2 빔) 로
      - P1 (시작 선 0.60 = 0.05 앞) = 놓침, P2 (0.20 앞) = 잡음, 찬 칸·지난 칸은 안 셈
      - 참 자세가 탐색 선에서 2 cm 비켜 달려도 (주행은 선 위라고 앎) 같은 결과
      - 칸 찾은 뒤 주차 길 (P3 끝을 지남) 은 탐색으로 안 셈 (P3 빔이어도 못 감)
      - 평행 줄 칸 자리는 진행 방향 따라 이름이 바뀌어도 자리로 빈 칸을 맞춤
실행: python3 -m pytest -q tools/learn/look/test_look_lead.py
"""

import numpy as np
from look_lead import measure, spots_of
from look_scene import REPO
from pinky_wall_parking_maneuver.lot_map import load_lot

MAP = f'{REPO}/src/pinky_wall_parking_sim/config/lot_v28_map.yaml'
LOT = load_lot(MAP, back=0.4)
START = (0.5, 0.37, 0.0)  # 첫 기록의 지도 자세 = 참 자세 원점
LINE_Y = 0.2986  # P 탐색 선 (try15 기록의 search_start goal)


def drive(free, off=0.0):
    """Return records of one drive; off = how far beside the line the robot truly
    runs (the drive thinks it is on the line).
    """
    recs = [
        {'t': 0.0, 'event': 'start', 'state': 'TO_EXIT', 'pose': list(START)},
        {
            't': 0.5,
            'event': 'row_pick',
            'state': 'TO_EXIT',
            'decision': {'choice': 'P'},
        },
        {
            't': 1.0,
            'event': 'search_start',
            'state': 'PERP_SEARCH',
            'goal': [1.7, LINE_Y, 0.0],
            'pose': [
                0.55,
                LINE_Y,
                0.0,
            ],  # 주행이 아는 자리 = 선 위 (참은 off 비켜 있음)
        },
        {'t': 10.5, 'event': 'slot_found', 'state': 'PERP_PARK'},
        {'t': 12.0, 'event': 'parked', 'state': 'PARKED', 'pose': [0.825, 0.13, -1.57]},
    ]
    path = [(0.0, 0.5, 0.37, 0.0), (0.9, 0.52, 0.33, -0.3)]
    path += [
        (1.0 + k, x, LINE_Y + off, 0.0)
        for k, x in enumerate(np.linspace(0.55, 1.0, 10))
    ]
    path += [
        (11.0, 1.2, 0.30, 0.0),
        (12.0, 0.825, 0.13, -1.57),
    ]  # 후면 주차: P3 끝 지남
    truth = np.array([[t, x - START[0], y - START[1], a] for t, x, y, a in path])
    return measure(LOT, recs, truth, free)


def test_near_slot_is_missed_and_the_next_caught():
    spots = spots_of(MAP)
    free = [spots[4], spots[3], spots[5]]  # 배치 번호 3~5 = P1~P3 (장면 주석)
    got = {r[2]: (r[3], r[4]) for r in drive(free)}
    assert set(got) == {'P1', 'P2', 'P3'} and got['P3'][1] == 'not_reached'
    assert got['P1'][1] == 'missed' and abs(got['P1'][0] - 0.05) < 0.002
    assert got['P2'][1] == 'caught' and abs(got['P2'][0] - 0.20) < 0.002


def test_taken_slots_are_not_counted():
    spots = spots_of(MAP)
    assert [r[2] for r in drive([spots[4]])] == ['P2']


def test_the_line_is_found_by_the_drive_pose_not_the_truth():
    spots = spots_of(MAP)
    got = {r[2]: (r[3], r[4]) for r in drive([spots[4], spots[3]], off=0.02)}
    assert got['P1'][1] == 'missed' and got['P2'][1] == 'caught'
    assert abs(got['P2'][0] - 0.20) < 0.002
