"""tools/learn/look/test_look_sim_data.py - 시뮬 녹화로 학습 자료 만들기 시험

역할: (look_sim_data, look_ask) 진짜 녹화 없이 확인 (가짜 녹화 꼴은 test_look_bag 것을 씀):
      - cases 파일의 배치 (parked) 와 장면 칸 번호 -> 차로 쪽·순서: 위 차로 왼쪽 N7 ~ N1, 오른쪽 A B C,
        아래 차로 왼쪽 M1 ~ M7, 오른쪽 P1 ~ P7 (옆 뒤 줄은 안 섞임)
      - 한 바퀴 (B 만 빈 배치, 위 차로 가운데를 곧게): 차로를 step 마다 한 장, 그림 모양은 학습 때와
        같고, 정답은 복제 환경이 정함 = B 를 잡을 수 있는 동안 "오른쪽", 지나친 뒤 "후진"
      - 물을 때 (look_ask): 모델이 고른 줄로 간 동안·후진 중에는 안 묻고, 그 줄 끝에서 간 횟수
        + 1 뒤 바로 물음
실행: cd ~/pinky_wall_parking && python3 -m pytest -q \
        tools/learn/look/test_look_sim_data.py
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import json  # 주행 기록
from types import SimpleNamespace  # 인자 묶음

import look_sim_data as sd  # 시험 대상
import numpy as np  # 배열
from look_ask import LaneAsk  # 시험 대상
from look_env import REVERSE, RIGHT  # 정답
from look_scene import REPO  # 저장소
from look_view import shape  # 그림 모양
from test_look_bag import CFG, LOT, VIEW, Msg, image_msg, photo  # 가짜 녹화

CASES = sd.parked_of(f'{REPO}/tools/sim/cases/lot_center.sh')
GAP = CFG['row']['par']['depth'][0]


def test_case_slots_map_to_the_rows_beside_each_lane():
    assert set(range(24)) - CASES['B_r'] == {1} and len(CASES['full']) == 24
    up, low = (sd.slot_order(LOT, s, GAP) for s in ('ENTER', 'TO_EXIT'))
    assert up == {1: list(range(23, 16, -1)), -1: [0, 1, 2]}
    assert low == {1: list(range(10, 17)), -1: list(range(3, 10))}
    env = sd.replica(CFG, LOT, 'ENTER', CASES['N3_f'])
    assert env.lane.rows[1].free() == [4] and not env.lane.rows[-1].free()
    assert env.view is env.views[CFG['view_cameras'].index('')]  # 시뮬 카메라


def drive_msgs(xs):
    """Return fake recorded messages of a straight drive along the upper lane."""
    frame, msgs = sd.lane_frame(LOT, 'ENTER'), []
    for k, x in enumerate(xs):
        t = 1.0 + k
        pose = Msg(t).put('6d', 8, x, 0, 0, 0, 0, 0)
        msgs.append((sd.TRUTH, t, bytes(pose.put('d', 8, 1.0).b)))
        rec = {'t': t, 'event': 'go', 'state': 'ENTER'}
        rec['pose'] = list(sd.compose(frame, (x, 0.0, 0.0)))
        msgs.append((sd.DEBUG, t, bytes(Msg().text(json.dumps(rec)).b)))
        msgs.append((sd.IMAGE, t, image_msg(t, photo((x, 0.0, 0.0)))))
    return msgs


def test_a_recorded_drive_gives_a_picture_and_an_oracle_answer_every_step(monkeypatch):
    xs = np.arange(-0.297, 1.40, 0.02)  # 출발은 차로 시작 뒤, 칸 경계를 피한 자리
    monkeypatch.setattr(sd.glob, 'glob', lambda p: ['x.mcap'])
    monkeypatch.setattr(sd, 'read_mcap', lambda f, topics: drive_msgs(xs))
    arg = SimpleNamespace(lot=LOT, scan='/scan', camera='')
    rows = sd.drive('bag', CFG, VIEW, CASES['B_r'], arg)
    gaps = np.diff([r[3][0] for r in rows])  # 물은 자리 사이 = step (영상 간격 0.02 로)
    assert len(rows) > 20 and np.all(gaps >= CFG['drive']['step'] - 1e-9)
    assert np.all(gaps < CFG['drive']['step'] + 0.02)
    pic, vec, a, pose = rows[0]
    assert pic.shape == shape(CFG) and vec.shape == (6,) and abs(pose[0] - xs[0]) < 1e-6
    acts = [r[2] for r in rows]
    assert RIGHT in acts and acts[-1] == REVERSE  # B 앞에서 오른쪽, 지나친 뒤 후진
    went = [r[1][3] - (r[3][0] - xs[0]) for r in rows]
    assert np.allclose(went, 0.0, atol=1e-5)  # 간 거리 = 출발에서


def test_no_asks_away_on_a_picked_row_or_backing_and_one_at_its_end():
    ask = LaneAsk(CFG, VIEW, LOT, sd.PRESETS)
    ask.start('ENTER')
    img = np.zeros(VIEW.cam.size[::-1], np.uint8)
    assert ask.image(img, (0.0, 0.0, 0.0)) is not None
    ask.record(
        {'event': 'row_pick', 'state': 'ENTER', 'decision': {'rule': 'model left'}}
    )
    assert ask.image(img, (0.3, 0.0, 0.0)) is None  # 고른 줄로 감
    ask.record({'event': 'brain_row_end', 'state': 'ENTER'})
    ob = ask.image(img, (0.31, 0.0, 0.0))
    assert ob is not None and ob['vec'][1] == 1 / 3  # 왼쪽 한 번
    ask.record({'event': 'brain_back', 'state': 'ENTER', 'length': 0.4})
    assert ask.image(img, (0.5, 0.0, 0.0)) is None  # 후진 중
    ask.record({'event': 'brain_resume', 'state': 'ENTER'})
    ob = ask.image(img, (0.2, 0.0, 0.0))
    assert ob is not None and ob['vec'][5] == 0.4  # 후진 합
    ask.record({'event': 'uturn_leg', 'state': 'UTURN'})
    assert ask.lane is None  # 차로를 떠남


def test_rare_sim_answers_are_repeated_more():
    from look_mix import balanced

    a = np.array([0] * 100 + [1] * 25 + [3] * 4)
    m, v, act, val = balanced((a[:, None], a[:, None], a, a.astype(float)))
    assert list(np.bincount(act, minlength=4)) == [100, 50, 0, 20]
    assert (m[:, 0] == act).all() and len(val) == len(act)
