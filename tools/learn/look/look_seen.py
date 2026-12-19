"""tools/learn/look/look_seen.py - 모델이 받은 그림에 양쪽 줄이 들어 있었는지 (인식 확인용 기록)

역할: 사용자 12-18 의도 = 출발 때 비전으로 "왼쪽엔 N, 오른쪽엔 평행" 을 인식하고, 한쪽이 차면 기억해 둔 다른 쪽을
      보러 감. 모델은 "줄이 있다" 를 따로 내놓지 않으므로, 모델이 물음을 받을 때 그림 (look_floor.Floor) 의
      어느 칸이 지도상 줄 선 자리인지 세어 기록한다 (시뮬 확인용, 모델 입력은 그대로).
      - row_cells: 지도 장면의 선 (화살표 빼고) 을 차로 좌표 칸으로 그림. 쪽 = 선 가운데의 차로 옆 (+ 왼쪽)
        이 차로 가운데 선 반폭 (row.entrance 의 가까운 끝) 보다 바깥인 선만
      - row_end: 차로 옆 줄 선 (그림 옆 반폭 안) 의 가장 먼 차로 x = 줄 탐색이 끝날 수 있는 자리 (12-18 try3:
        아래 차로 P 줄 끝 1.47 m 가 preset 길이 1.45 보다 멀어 줄 끝 영상을 버림 -> 답 없음)
      - seen: 쪽마다 [본 선 칸 수, 그 칸의 평균 밝기] (선은 흰색, 바닥은 어두움; 주차 차가 가리면 다른 밝기)
실행: 라이브러리 (look_pick_node.py)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import os  # 경로

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 배열
import yaml  # 지도
from pinky_wall_parking_maneuver.pose_math import relative  # 차로 좌표


def lane_lines(lot_file, frame, near, far=np.inf):
    """Return the map row lines (no arrows) as (2, 2) lane-frame end points whose
    middle is between near and far (m) sideways from the lane center.
    """
    with open(lot_file) as f:
        lot = yaml.safe_load(f)
    with open(os.path.join(os.path.dirname(lot_file), lot['scene'])) as f:
        lines = yaml.safe_load(f)['lines']
    out = []
    for ln in lines:
        if ln['name'].startswith('arrow'):
            continue
        p = np.array([relative(frame, (*q, 0.0))[:2] for q in (ln['p0'], ln['p1'])])
        if near <= abs(p[:, 1].mean()) <= far:
            out.append(p)
    return out


def row_end(lot_file, frame, near, far):
    """Return the farthest lane x (m) of the row lines beside the lane (between near
    and far sideways): where a row search can end.
    """
    return max(float(p[:, 0].max()) for p in lane_lines(lot_file, frame, near, far))


def row_cells(floor, lot_file, frame, near):
    """Return {side: (rows, cols)} picture cells of the map row lines on each side
    (1 left, -1 right) of the lane frame; near = lines closer to the lane center
    than this (m) are lane marks, not rows.
    """
    cells = {1: set(), -1: set()}
    for p in lane_lines(lot_file, frame, near):
        k = np.linspace(0.0, 1.0, int(np.hypot(*(p[1] - p[0])) / floor.c) + 2)
        x, y = p[0, 0] + k * (p[1, 0] - p[0, 0]), p[0, 1] + k * (p[1, 1] - p[0, 1])
        i, j, ok = floor.index(x, y)
        cells[1 if p[:, 1].mean() > 0 else -1].update(zip(i[ok], j[ok], strict=True))
    return {s: tuple(np.array(sorted(c)).T) if c else None for s, c in cells.items()}


def seen(floor, cells):
    """Return {side: [seen line cells, their mean gray]} of the picture so far."""
    out = {}
    for side, c in cells.items():
        ok = np.isfinite(floor.best[c]) if c is not None else np.zeros(0, bool)
        gray = floor.gray[c][ok] if c is not None else np.zeros(0)
        out[side] = [int(ok.sum()), round(float(gray.mean()), 1) if len(gray) else None]
    return out
