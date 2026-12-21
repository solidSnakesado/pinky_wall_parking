"""tools/learn/look/look_around.py - 차로 둘레의 세워진 것: 찬 칸의 물체, 벽, 기둥, 뒤쪽 줄, 그 밖의 상자

역할: 카메라와 라이다에 보이는 세워진 상자 (synth_scene 물체 꼴) 를 만든다.
      - objects: 줄의 찬 칸마다 물체 하나 (칸 안, 네모 또는 둥근 것). 카메라에 보이는 몸 (box) 과 라이다에
        찍히는 부분 (scan) 의 크기를 따로 뽑는다 (12-18 시뮬: 주차된 로봇이 카메라엔 가는 줄무늬, 라이다엔
        칸 폭의 1/3 쯤 되는 호 = 카메라로는 빈 칸처럼 보여도 라이다에 찍히면 찬 칸)
      - around: 주차 칸이 아닌 것들. 12-18 시뮬 녹화 확인에서 스캔에는 벽·기둥·N 줄 뒤의 M 줄까지 찍혔는데
        학습 그림에는 없어 모델이 못 읽었다 -> 회차마다 무작위로 넣는다 (한 주차장 모양을 외우지 않게):
        쪽마다 줄 뒤 벽, 직각 줄 뒤에 맞붙은 줄의 물체, 기둥, 차로 끝 벽, 그 밖의 상자.
        모두 빈 칸 안과 차로 (가운데에서 줄 입구 최소 거리 안) 는 피한다 = 빈 칸은 라이다에 빈 틈으로 남는다
      - 기둥 (12-20 사용자 카드 "기둥은 칸 사이 틈에"): v28 처럼 칸이 아닌 기둥 틈 (row.gap) 가운데나 줄 끝 밖
        (틈 반) 에만, 깊이는 줄 안 아무 데 (자료를 여러 주차장으로). 12-17 실물: 입구 쪽 기둥이 카메라 선을 가려
        빈 칸을 못 알아봄 (지금 실물 v28 은 뒤쪽, 사용자 12-20) -> 정답은 그림에 보이는 것만 (look_rows.known:
        칸마다 두 나눔 선 또는 라이다) = 입구 기둥에 가린 빈 칸은 모르는 칸. 전에는 나눔 선 위에 세워 두께
        4 cm 가 양쪽 칸 안으로 2 cm (> 라이다 칸 여유 occ_margin 1 cm) 들어감 -> 빈 칸 22 % 가 라이다로 찬
        칸처럼 보이는데 정답은 다가감 = 모델이 칸 안 물체 점을 무시하도록 배움
      - gapped: 무작위 줄의 기둥 틈 자리 (칸마다 시작)
좌표: 차로 좌표 (look_scene). 값은 config/look.yaml object, around.
실행: 라이브러리 (look_scene.py)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
from dataclasses import replace  # 뒤쪽 줄 = 같은 줄을 뒤로 옮긴 것

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 기둥 틈 고르기
from synth_scene import uni  # 범위에서 뽑기


def objects(rng, row, oc, look):
    """Return the standing boxes (synth_scene object dicts) in the taken slots."""
    out = []
    for k in row.taken:
        sx = row.pitch * uni(rng, look['fill'])
        sy = row.depth * uni(rng, look['fill'])
        cx = row.slot_x(k) + row.pitch / 2 + rng.uniform(-1, 1) * (row.pitch - sx) / 2
        cy = row.side * (row.ent + row.depth / 2)
        mortar = None
        if rng.random() < oc['mortar_p']:
            mortar = tuple(uni(rng, oc[n]) for n in ('mortar_pitch', 'mortar_w'))
            mortar += (uni(rng, oc['mortar_gray']),)
        out.append(
            {
                'box': (cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2),
                'gray': uni(rng, oc['gray']),
                'h': uni(rng, look['height']),
                'mortar': mortar,
                'hidden': True,
                'round': rng.random() < look['round_p'],
            }
        )
        fx, fy = (uni(rng, look['lidar_fill']) / 2 for _ in range(2))  # 칸 대비
        px, py = row.pitch * fx, row.depth * fy
        out[-1]['scan'] = (cx - px, cx + px, cy - py, cy + py)
    return out


def gapped(rng, x0, pitch, n, gap):
    """Return the start of each of n slots from x0 with up to gap['max'] pillar gaps
    (gap['width']) between slots.
    """
    k = int(rng.integers(0, min(gap['max'], n - 1) + 1))
    at = rng.choice(np.arange(1, n), size=k, replace=False) if k else []
    return [x0 + i * pitch + gap['width'] * sum(j <= i for j in at) for i in range(n)]


def pillar_spots(row, width):
    """Return the pillar x of a row: the middle of each pillar gap and half a gap
    outside both row ends (never inside a slot).
    """
    ends = [row.slot_x(k) + row.pitch for k in range(row.n - 1)]
    inner = [
        (e + row.slot_x(k + 1)) / 2
        for k, e in enumerate(ends)
        if row.slot_x(k + 1) - e > 1e-6
    ]
    return [row.x0 - width / 2, *inner, row.x1 + width / 2]


def around(rng, rows, span, length, cfg):
    """Return the standing boxes that are not parked objects, between span (x0, x1)
    around a lane of this length.
    """
    a, oc, look = cfg['around'], cfg['synth']['objects'], cfg['object']
    clear, wide, out = cfg['row']['entrance'][0], 2 * cfg['grid']['side'], []

    def box(x0, x1, y0, y1):
        b = (x0, x1, min(y0, y1), max(y0, y1))
        out.append({'box': b, 'gray': uni(rng, oc['gray']), 'h': a['height']})
        out[-1].update(mortar=None, hidden=True)

    edges = {}
    for s, row in rows.items():
        edge = row.ent + row.depth if row else uni(rng, a['open'])  # 줄 뒤 (옆 거리)
        if row and row.kind == 'perp' and rng.random() < a['back_row_p']:
            p = rng.random()  # 맞붙은 뒤쪽 줄의 찬 칸
            taken = tuple(k for k in range(row.n) if rng.random() < p)
            out += objects(rng, replace(row, ent=edge, taken=taken), oc, look)
            edge += row.depth
        if rng.random() < a['wall_p']:
            y = edge + uni(rng, a['wall_gap'])
            box(span[0], span[1], s * y, s * (y + a['thick']))
        spots = pillar_spots(row, cfg['row']['gap']['width']) if row else []
        k = int(rng.integers(0, min(a['pillars'], len(spots)) + 1)) if row else 0
        at = rng.choice(spots, size=k, replace=False) if k else []  # 틈·줄 끝
        for px in at:  # 깊이 = 줄 안 아무 데 (머리말)
            py = rng.uniform(row.ent, row.ent + row.depth - a['thick'] / 2)
            box(px - a['thick'] / 2, px + a['thick'] / 2, s * py, s * (py + a['thick']))
        edges[s] = (row, edge)
    if rng.random() < a['end_p']:
        x = max([length] + [r.x1 for r in rows.values() if r]) + uni(rng, a['end_gap'])
        box(x, x + a['thick'], -wide, wide)
    for _ in range(int(rng.integers(0, a['clutter'] + 1))):
        s, sx, sy = (
            int(rng.choice(list(rows))),
            uni(rng, a['size']),
            uni(rng, a['size']),
        )
        x, (row, edge) = rng.uniform(span[0], span[1] - sx), edges[s]
        beside = row and x + sx > row.x0 and x < row.x1  # 줄 옆이면 줄 뒤로
        y = rng.uniform(edge if beside else clear, wide)
        box(x, x + sx, s * y, s * (y + sy))
    return [dict(o, extra=True) for o in out]  # 찬 칸의 물체와 구분
