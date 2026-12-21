"""tools/learn/look/look_scene.py - 무작위 차로 장면: 좌우 칸 줄 (없음 / 평행 / 직각), 물체, 화살표

역할: "선을 보고 다가갈 쪽 고르기" 학습 (look_env.py) 의 장면. 회차마다 다른 주차장 차로 하나를 뽑는다: 쪽마다
      줄이 없거나 평행·직각 줄이 있고, 줄 시작·입구 거리·칸 크기·찬 칸이 모두 달라 한 주차장의 자리를 외울 수
      없다 (사용자 12-17: 여러 주차장에 대응). 바닥 밝기·물체 무늬는 칸 인식 학습의 합성 장면
      (slot/synth_scene.Scene, shade, see_object) 을 그대로 쓴다. 값은 config/look.yaml.
좌표: 차로 좌표 = 출발이 원점, 진행 방향 +x, 왼쪽 +y. 줄 side +1 = 왼쪽, -1 = 오른쪽. 입구 = 차로 쪽 선.
실행: 라이브러리 (look_view.py, look_env.py, test_look_scene.py)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math  # 각도
import os  # 경로
import sys  # 패키지 경로
from dataclasses import dataclass, field  # 줄, 차로 묶음

# --- 외부 라이브러리 ---------------------------------------------------------------
import yaml  # 설정

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SLOT = os.path.join(HERE, '../slot')  # 칸 인식 학습 도구 (합성 장면, seg.yaml)
sys.path[:0] = [HERE, SLOT] + [
    os.path.join(REPO, 'src/pinky_wall_parking_' + p) for p in ('maneuver', 'vision')
]  # 빌드 없이 패키지
from look_around import around, gapped, objects  # noqa: E402  세워진 것, 기둥 틈
from look_map import map_rows  # noqa: E402  지도 줄
from synth_scene import Scene, uni  # noqa: E402  바닥 장면

SIDES = (1, -1)  # 왼쪽, 오른쪽


def load_cfg(path=None):
    """Return the look config with the synth floor / object / image values of the
    slot model (seg.yaml) under 'synth'.
    """
    with open(path or os.path.join(HERE, 'config/look.yaml')) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(SLOT, 'config/seg.yaml')) as f:
        cfg['synth'] = yaml.safe_load(f)['synth']
    return cfg


@dataclass
class Row:
    side: int  # +1 왼쪽 / -1 오른쪽
    kind: str  # 'par' 평행 / 'perp' 직각
    x0: float  # 줄 시작 (차로 방향)
    pitch: float  # 칸 하나의 차로 방향 길이
    n: int  # 칸 수
    ent: float  # 차로 가운데 -> 입구 옆 거리
    depth: float  # 입구 -> 칸 뒤
    taken: tuple = ()  # 찬 칸 번호
    lines: list = field(default_factory=list)  # 이 줄의 바닥 선
    starts: tuple = ()  # 칸마다 시작 (지도 줄: 기둥 틈, look_map), 비면 x0 + k pitch

    @property
    def x1(self):
        return self.slot_x(self.n)

    def free(self):
        return [k for k in range(self.n) if k not in self.taken]

    def slot_x(self, k):
        """Return the start x of slot k (k = n: the end of the last slot)."""
        if not self.starts:
            return self.x0 + k * self.pitch
        return self.starts[k] if k < self.n else self.starts[-1] + self.pitch


@dataclass
class Lane:
    length: float  # 차로 길이 (출발 ~ 끝)
    rows: dict  # side -> Row 또는 None
    scene: Scene  # 바닥 장면 (선, 밝기, 물체)
    lateral: float  # 로봇이 차로 가운데에서 벗어난 옆 거리
    start: float = 0.0  # 출발 자리 (차로 시작 0 보다 뒤 = 음수: 입구 밖에서 들어옴)


def row_lines(row, back=True, front=False):
    """Return the floor lines of a row: parallel = lane line + curb line + dividers,
    perpendicular = dividers (+ back line, + entrance line).
    """
    s, a, b = row.side, row.ent, row.ent + row.depth
    xs = sorted(
        {round(row.slot_x(k) + d, 6) for k in range(row.n) for d in (0, row.pitch)}
    )
    lines = [((x, s * a), (x, s * b)) for x in xs]
    if row.kind == 'par' or front:
        lines.append(((row.x0, s * a), (row.x1, s * a)))
    if row.kind == 'par' or back:
        lines.append(((row.x0, s * b), (row.x1, s * b)))
    return lines


def taken_slots(rng, n, c):
    """Return the taken slot numbers of a row of n slots (full / empty / mixed)."""
    r = rng.random()
    if r < c['full_p']:
        return tuple(range(n))
    if r < c['full_p'] + c['empty_p']:
        return ()
    p = rng.random()
    return tuple(k for k in range(n) if rng.random() < p)


def make_row(rng, side, c, spec=None, reach=None):
    """Return a random Row on side (None = no row), or the row of a preset spec
    [kind, start (or the start of each slot), pitch, slots, entrance, depth] with
    random taken slots; reach = the row fills the lane up to there (row.to_end).
    """
    if spec is None:
        if rng.random() < c['none_p']:
            return None
        kind = 'par' if rng.random() < c['par_p'] else 'perp'
        k = c[kind]
        n = int(rng.integers(k['slots'][0], k['slots'][1] + 1))
        pitch, x0 = uni(rng, k['pitch']), uni(rng, c['start'])
        if reach is not None:  # 줄이 차로 끝까지 (틈 한 개 몫을 남김)
            x0 = uni(rng, c['to_end']['start'])
            n = max(k['slots'][0], int((reach - x0 - c['gap']['width']) // pitch))
        spec = [kind, gapped(rng, x0, pitch, n, c['gap']), pitch, n]
        spec += [uni(rng, c['entrance']), uni(rng, k['depth'])]
    kind, x0, pitch, n, ent, depth = spec
    starts = tuple(x0) if isinstance(x0, (list, tuple)) else ()
    x0 = starts[0] if starts else x0
    row = Row(side, kind, x0, pitch, int(n), ent, depth, taken_slots(rng, int(n), c))
    row.starts = starts
    k = c['perp']
    back, front = rng.random() < k['back_p'], rng.random() < k['front_p']
    row.lines = row_lines(row, back, front)
    return row


def arrow(x, c):
    """Return the lines of a floor arrow on the lane center at x (shaft + V head)."""
    tip, a = x + c['shaft'], math.radians(c['deg'])
    dx, dy = c['head'] * math.cos(a), c['head'] * math.sin(a)
    head = [((tip, 0.0), (tip - dx, k * dy)) for k in (1, -1)]
    return [((x, 0.0), (tip, 0.0))] + head


def sample_lane(rng, cfg, preset=None, free=None):
    """Return a random Lane (or the lane of cfg presets[preset] with random taken
    slots, floor and objects); free = {side: free slot numbers} fixes the taken
    slots of those rows before the objects are put in.
    """
    lc, rc, fl = cfg['lane'], cfg['row'], cfg['synth']['floor']
    pre = cfg['presets'][preset] if preset else {}
    if 'map' in pre:  # 지도의 그 차로 양쪽 줄 (look_map)
        specs = map_rows(os.path.join(REPO, cfg['lot_map']), pre['map'])
    else:
        specs = {s: pre.get(n) for s, n in ((1, 'left'), (-1, 'right')) if n in pre}
    length = pre.get('length') or uni(rng, lc['length'])
    reach = length if not pre and rng.random() < rc['to_end']['p'] else None
    rows = {
        s: make_row(rng, s, rc, specs.get(s), reach) if not pre or s in specs else None
        for s in SIDES
    }
    ends = [r.x1 for r in rows.values() if r]
    if reach is not None and ends:  # 줄마다 끝이 차로 끝을 넘음 (look.yaml)
        length = min(ends) - uni(rng, rc['to_end']['over'])
    for s, keep in (free or {}).items():
        rows[s].taken = tuple(k for k in range(rows[s].n) if k not in keep)
    lines = [ln for r in rows.values() if r for ln in r.lines]
    n = int(rng.integers(lc['arrows'][0], lc['arrows'][1] + 1))
    for _ in range(n):
        lines += arrow(rng.uniform(0.0, length), lc['arrow'])
    ang, g = rng.uniform(0, 2 * math.pi), uni(rng, fl['grad'])
    side = cfg['grid']['side']
    blobs = [
        (
            rng.uniform(0.0, length),
            rng.uniform(-side, side),
            uni(rng, fl['blob_r']),
            uni(rng, fl['blob_gain']),
        )
        for _ in range(int(rng.integers(fl['blobs'][0], fl['blobs'][1] + 1)))
    ]
    sc = Scene(
        lines,
        uni(rng, rc['line_w']),
        uni(rng, rc['line_gray']),
        uni(rng, fl['gray']),
        (g * math.cos(ang), g * math.sin(ang)),
        blobs,
        light_min=fl['light_min'],
    )
    for r in rows.values():
        if r:
            sc.objects += objects(rng, r, cfg['synth']['objects'], cfg['object'])
    start = -(pre['back'] if 'back' in pre else uni(rng, lc['back']))
    far = cfg['object']['lidar_range']  # 라이다에 보이는 데까지 둘레를 채움
    sc.objects += around(rng, rows, (start - far, length + far), length, cfg)
    return Lane(length, rows, sc, uni(rng, lc['lateral']), start)
