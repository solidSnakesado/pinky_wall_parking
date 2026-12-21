"""tools/learn/look/look_rows.py - 그림에 보이는 빈 칸과 그 칸을 다시 잡으러 물러날 자리

역할: 정답 판단 (look_oracle) 과 환경의 후진 (look_env) 이 같은 규칙을 쓰게 한 곳에 둔다.
      - known: 그림에 있는 빈 칸 (빈 칸 여부는 장면의 참값) = 둘 중 하나
        카메라 (slot_seen): 그 칸의 두 나눔 선을 카메라가 직접 봄 (가려지지 않은 선 칸이 선마다 하나 넘게; 규칙
        직각 탐색 = 나눔 선 쌍). 12-20 사용자 카드 "칸마다 두 나눔 선": 전엔 줄 단위 (그 줄 선 칸 oracle.seen_cells
        이상 + 칸 시작이 본 선 범위 안) 라 기둥 등에 가려 그 칸 선을 못 본 칸도 앎 (카메라로만 앎의 약 70 %, 추정)
        라이다 (lidar_free, 12-20 사용자 카드 "라이다도 본 칸으로"): 주행 라이다 칸 보기 (lot_look.RowLook.state
        'free') 와 같은 규칙을 그림의 라이다 장으로: 칸 입구 쪽 절반에 빛이 지나갔고 (SWEPT), 칸 안 (옆·뒤는
        occ_margin 안쪽) 에 물체 점 (HIT) 이 없고, 네 모서리가 한 스캔의 라이다 거리 안. 환경 스캔 한 번 = 주행이
        한 걸음 동안 받는 여러 장 (min_hits 이상) 이라 장 수는 안 셈. 전에는 카메라만이라 U 턴 자리 (P 줄 선 10 칸
        < 15) 에서 P1 을 모름 = 직진이 정답이었고, 규칙은 같은 자리에서 라이다로 알고 주차 (12-20 r07)
      - back_spot: 그림에 있는 지나친 빈 칸 중 가장 가까운 칸을 다가가기로 잡을 수 있는 자리보다 한 판단 걸음
        (drive.step) 더 뒤 (창 뒤쪽 안, 출발 자리보다 뒤는 아님). 12-18 사용자 카드: 후진 = 이 자리까지 한 번의
        움직임. 12-20 r15·r27·r28: 닿음 경계에 딱 서면 1 cm 차이로 정답이 갈려 (배울 수 없음) 입구 앞에서 후진을
        298 번 되풀이 -> 한 걸음 안쪽 (다음 물음에서도 닿음)
      주행 쪽 같은 규칙 = lot_brain_back (칸 앞 선이 그림 뒤쪽 안, 다가가기와 같은 닿음, 판단 구간 = 출발 자리 뒤 아님,
      후진 끝 여유 = 같은 한 걸음 lot_brain.ASK_STEP)
좌표: 차로 좌표 (look_scene). lead = env.lead (주행과 같은 lot_reach.join_lead).
실행: 라이브러리 (look_env.py, look_oracle.py)
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 칸 격자
from look_lidar import HIT, SWEPT  # 라이다 그림 값
from look_scene import SIDES  # 쪽
from pinky_wall_parking_maneuver.fusion_params import FusionParams  # occ_margin

MARGIN = FusionParams().occ_margin  # 칸 옆·뒤 여유 (주행 RowLook 과 같음)


def lidar_free(env, row, k):
    """Return True if the picture's lidar shows slot k of row free (see the header)."""
    mos, s, c = env.mos, row.side, env.mos.c
    x0 = row.slot_x(k)
    x1 = x0 + row.pitch
    corners = np.array(
        [(x, s * (row.ent + d)) for x in (x0, x1) for d in (0, row.depth)]
    )
    at = np.asarray(mos.scans, float).reshape(-1, 2)
    if not len(at):
        return False
    far = np.linalg.norm(at[:, None] - corners[None], axis=2).max(axis=1)
    if far.min() > env.cfg['object']['lidar_range']:
        return False
    X, D = np.meshgrid(
        np.arange(x0 + MARGIN, x1 - MARGIN, c) + c / 2,
        np.arange(0.0, row.depth - MARGIN, c) + c / 2,
    )
    i, j, ok = mos.index(X.ravel(), s * (row.ent + D.ravel()))
    v, d = mos.lidar[i[ok], j[ok]], D.ravel()[ok]
    return not (v == HIT).any() and bool((v[d <= row.depth / 2] == SWEPT).any())


def slot_seen(env, row, k):
    """Return True if the camera saw both dividers of slot k of row (header)."""
    m = env.mos
    a, b = sorted(
        row.side * d for d in (row.ent + 2 * m.c, row.ent + row.depth - 2 * m.c)
    )
    for x in (row.slot_x(k), row.slot_x(k) + row.pitch):  # 입구·뒤 선 끝은 뺀 나눔 선
        j = int(np.floor((x - m.x0) / m.c))
        cols = slice(max(j - 1, 0), j + 2)
        line = m.masks[row.side][:, cols] & m.clear[:, cols]
        y = m.Y[:, cols]
        if not (line & (y > a) & (y < b) & (abs(m.X[:, cols] - x) < m.c)).any():
            return False
    return True


def known(env, side):
    """Return the free slots of the row on side that the picture shows."""
    row = env.lane.rows[side]
    if row is None:
        return []
    return [k for k in row.free() if slot_seen(env, row, k) or lidar_free(env, row, k)]


def row_seen(env, side):
    """Return True if the picture shows the row on side: its lines (camera) or a
    free slot of it (known; look_env blind).
    """
    cut = env.cfg['oracle']['seen_cells']
    return env.mos.seen_cells(side) >= cut or bool(known(env, side))


def back_spot(env):
    """Return where to back up to catch the nearest passed free slot the picture
    shows (one decision step inside the catch, in the picture's back window, not
    behind the start, and where an approach still has room: LookEnv.go_to), or None.
    """
    reach = env.far + env.lead  # 다가가는 동안 가는 앞 거리 + 닿는 최소 앞 거리
    step = env.cfg['drive']['step']  # 한 판단 걸음 안쪽 (file header)
    lo = max(env.lane.start + reach + step, env.x - env.view.g['window']['back'])
    xs = [env.lane.rows[s].slot_x(k) for s in SIDES for k in known(env, s)]
    xs = [x for x in xs if lo <= x < env.x + reach]
    room = env.lane.length - 2 * env.far  # 다가갈 길 남는 끝 (12-21: 전엔 안 봐 맴돎)
    spot = min(max(xs) - reach - step, room) if xs else None
    return spot if spot is not None and env.lane.start <= spot < env.x else None
