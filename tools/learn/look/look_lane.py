"""tools/learn/look/look_lane.py - 녹화에서 차로 좌표 정하기 (주행이 아는 지도 자세로)

역할: 녹화 그림 (look_bag.py) 을 차로와 나란히 그리려면 로봇의 차로 기준 자세가 필요하다. 시뮬은 회차마다 출발을
      ±3 도 흔들어 놓으므로 출발 자세를 그대로 쓰면 그림이 기운다 (12-18: 1.1 도 기울었음). 그래서 주행이 스스로
      아는 지도 자세를 쓴다 (실물도 이렇게 알게 됨):
      - anchor: 입구 화살표로 자세를 고친 기록 (lot_drive/debug 의 arrow_fix) 보다 뒤 틱의 첫 기록 지도 자세와 그때의
        ground_truth 자세. 그 앞뒤 자세는 ground_truth 로 움직인 만큼 옮겨서 얻는다
      - lane_frame: 차로 = 지도의 입구 화살표 선 (꼬리가 원점, 화살표 방향이 +x). 아래 차로 (TO_EXIT) 는 마지막
        U 턴 화살표 선 (v28: arrow_uturn_out_b, 학습 preset v28_lower 와 같은 원점)
실행: 라이브러리 (look_bag.py, look_pick_node.py)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import json  # 주행 기록
import os  # 경로
import sys  # 패키지 경로

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 각도
import yaml  # 지도
from look_scene import REPO  # 저장소 폴더

sys.path.insert(0, os.path.join(REPO, 'tools/real'))  # 녹화 읽개
from bag_decode import odom_at  # noqa: E402  시각의 자세
from bag_msgs import dec_string  # noqa: E402  기록 풀기

DEBUG = '/lot_drive/debug'


def lane_frame(lot_file, lane='ENTER'):
    """Return the map pose of the lane frame: the tail of the arrow line the lane
    starts from (ENTER = the entry arrow, TO_EXIT = the last U-turn arrow), heading
    along the arrow.
    """
    with open(lot_file) as f:
        lot = yaml.safe_load(f)
    with open(os.path.join(os.path.dirname(lot_file), lot['scene'])) as f:
        lines = {ln['name']: ln for ln in yaml.safe_load(f)['lines']}
    name = lot['entry'] if lane == 'ENTER' else lot['uturn'][-1]
    (ax, ay), (bx, by) = (lines[name][k] for k in ('p0', 'p1'))
    return ax, ay, float(np.arctan2(by - ay, bx - ax))


def anchor(msgs, truth):
    """Return (map pose, ground-truth pose) of the first drive record of a later tick
    than the entry arrow fix (the first record when there was no fix).
    """
    recs = [json.loads(dec_string(d)) for k, _, d in msgs if k == DEBUG]
    fix = [r['t'] for r in recs if r['event'] == 'arrow_fix' and r.get('arrow')]
    # 고친 틱의 기록은 고치기 전 자세를 담을 수 있음 (자세는 틱 처음에 계산) -> 다음 틱
    r = next((r for r in recs if r['t'] > fix[0]), recs[-1]) if fix else recs[0]
    print(f'  닻: {r["event"]} t {r["t"]} (화살표 고침 {"있음" if fix else "없음"})')
    if not truth[0, 0] <= r['t'] <= truth[-1, 0]:
        raise SystemExit('주행 기록의 시각이 ground_truth 시각 범위 밖')
    return r['pose'], odom_at(truth, r['t'])
