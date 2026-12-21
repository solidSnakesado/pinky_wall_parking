"""tools/learn/look/look_map.py - 지도 파일에서 차로 좌표와 그 차로 양쪽 줄의 칸 자리 읽기

역할: 합성 환경의 v28 차로 (config/look.yaml presets 의 map) 와 시뮬 녹화 정답 (look_sim_data 의 복제 환경) 이
      주행과 같은 지도 파일 하나를 쓰게 한다 (12-20 사용자 카드 "지도에서 읽기"). 전에는 칸 자리를 look.yaml 에
      손으로 옮겨 1 cm 어긋나고 기둥 틈 (N4~N1, P5~P7, M5~M7 약 6 cm) 이 빠져, U 턴 P1 이 못 닿는 칸이 되어 정답이
      직진이었음 (simdata5 r07). 모델 입력 (그림·숫자) 은 칸 자리를 쓰지 않음 (바뀌지 않음).
      - lane_frame: 차로 = 지도의 입구 화살표 선 (꼬리가 원점, 화살표 방향이 +x). 아래 차로 (TO_EXIT) 는 마지막
        U 턴 화살표 선 (look_lane 에서 옮김)
      - map_rows: 차로 양쪽의 가장 가까운 줄 = make_row 인자 [종류, 칸 시작들, 칸 길이, 칸 수, 입구, 깊이].
        칸 자리는 주행과 같은 lot_look.slot_boxes (칸 가운데·길이·폭) 를 차로 좌표로 옮김
실행: 라이브러리 (look_scene, look_lane, look_sim_data, test_look_map)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import functools  # 한 번만 읽기
import os  # 경로

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 각도
import yaml  # 지도
from pinky_wall_parking_maneuver.lot_look import slot_boxes  # 칸 자리 (주행과 같음)
from pinky_wall_parking_maneuver.lot_map import load_lot  # 지도
from pinky_wall_parking_maneuver.pose_math import relative  # 차로 좌표로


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


def rounded(v):
    """Round a length (m) to the map's 0.1 mm (drops the frame math residue)."""
    return round(float(v), 4)


@functools.cache
def map_rows(lot_file, lane):
    """Return {1 left, -1 right: row spec} of the nearest map row on each side of
    lane (see the file header).
    """
    frame, lot = lane_frame(lot_file, lane), load_lot(lot_file)
    best = {}
    for name in [*lot.rows, *lot.perp]:
        boxes = []
        for _, b in slot_boxes(lot, name, frame[2]):
            x, y, _ = relative(frame, (b[0], b[1], frame[2]))
            boxes.append((x - b[4] / 2, abs(y) - b[3] / 2, b[4], b[3], np.sign(y)))
        side, near = boxes[0][4], min(e for _, e, *_ in boxes)
        if side not in best or near < best[side][0]:
            best[side] = (near, name, sorted(boxes))
    out = {}
    for side, (ent, name, boxes) in best.items():
        kind = 'perp' if name in lot.perp else 'par'
        starts = [rounded(x) for x, *_ in boxes]
        pitch = rounded(np.mean([p for *_, p, _, _ in boxes]))
        out[int(side)] = [
            kind,
            starts,
            pitch,
            len(starts),
            rounded(ent),
            rounded(boxes[0][3]),
        ]
    return out
