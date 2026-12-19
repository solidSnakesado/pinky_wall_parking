"""tools/learn/look/look_rows.py - 그림에 보이는 빈 칸과 그 칸을 다시 잡으러 물러날 자리

역할: 정답 판단 (look_oracle) 과 환경의 후진 (look_env) 이 같은 규칙을 쓰게 한 곳에 둔다.
      - known: 그쪽 줄의 선을 충분히 봤고 (oracle.seen_cells) 칸 시작 선이 본 선 범위 안인 빈 칸 = 그림에
        있는 빈 칸 (빈 칸 여부는 장면의 참값, 실물은 라이다 빈 틈으로 앎)
      - back_spot: 그림에 있는 지나친 빈 칸 중 가장 가까운 칸을 다가가기로 잡을 수 있는 자리 (창 뒤쪽 안,
        출발 자리보다 뒤는 아님). 12-18 사용자 카드: 후진 = 이 자리까지 한 번의 움직임
좌표: 차로 좌표 (look_scene). 판단은 차로의 lead 를 모름 -> 가장 큰 값 (approach.lead 최대).
실행: 라이브러리 (look_env.py, look_oracle.py)
"""

# --- 이 폴더 -----------------------------------------------------------------------
from look_scene import SIDES  # 쪽


def known(env, side):
    """Return the free slots of the row on side that the picture shows."""
    row = env.lane.rows[side]
    if row is None or env.mos.seen_cells(side) < env.cfg['oracle']['seen_cells']:
        return []
    return [k for k in row.free() if row.slot_x(k) <= env.mos.seen_to(side)]


def back_spot(env):
    """Return where to back up to catch the nearest passed free slot the picture
    shows (in the picture's back window, not behind the start), or None.
    """
    reach = env.far + env.cfg['approach']['lead'][1]  # 다가가는 동안 가는 앞 거리
    lo = max(env.lane.start + reach, env.x - env.view.g['window']['back'])
    xs = [env.lane.rows[s].slot_x(k) for s in SIDES for k in known(env, s)]
    xs = [x for x in xs if lo <= x < env.x + reach]
    return max(xs) - reach if xs else None
