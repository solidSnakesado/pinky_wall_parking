"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_map.py - 주차장 지도 (차로 길·칸 줄 위치) 읽기와 계산

역할: 주차장 주행 (lot_drive) 이 차로를 따라갈 때 쓰는 지도. 실제 자동 발레 주차 (AVP) 처럼 길은 지도로 가고,
      어느 칸이 비었는지는 지도에 없다 (탐색 노드가 카메라·라이다로 판단). ROS 미사용.
- 지도 파일 (YAML): scene (선 좌표가 든 장면 파일, 지도 파일 폴더 기준), rows (줄 이름 -> kind, lane (차선 쪽 선 이름),
  curb (반대쪽 선 이름), dividers (나눔 선 이름 앞부분), slots (칸 이름, 진행 순서)). 좌표 숫자는 장면 선을 그대로 써서
  두 파일에 같은 숫자를 두 번 적지 않음. entry (입구 화살표 선 이름): 출발 자세 = 그 선 꼬리 (p0), 방향 = p0 -> p1
  (도면의 입구 길 가운데). entry 가 없으면 장면 start. 장면 좌표 = 지도 좌표
- 계산: 진행 방향 (출발 방향과 같은 쪽 차선 방향), 칸 쪽 (진행 기준 +1 오른쪽 / -1 왼쪽), 나눔 선 위치 (진행 방향 거리),
        탐색 시작 자세 (첫 나눔 선 lead 앞, 차선 쪽 선에서 offset 만큼 로봇 쪽), 탐색 거리, 칸 중심 (평가 정답), 칸 크기
좌표: 지도 좌표 m, 각도 rad
실행: 라이브러리 (lot_drive, lot_sim.launch.py, test_lot_map)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
from dataclasses import dataclass                                                   # 줄 묶음
import math                                                                         # 각도
from pathlib import Path                                                            # 장면 파일 경로

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np                                                                  # 벡터
import yaml                                                                         # 지도·장면 파일


@dataclass
class Row:
    name:  str                                                                      # 줄 이름 (PAR, N, M, P)
    kind:  str                                                                      # parallel | perp
    lane:  np.ndarray                                                               # 차선 쪽 선 양 끝 (2, 2)
    curb:  np.ndarray                                                               # 반대쪽 선 양 끝 (2, 2)
    divs:  list                                                                     # 나눔 선 양 끝 [(2, 2), ...]
    slots: list                                                                     # 칸 이름 (진행 순서)


@dataclass
class Lot:
    start: tuple                                                                    # 출발 자세 (x, y, yaw)
    rows:  dict                                                                     # 줄 이름 -> Row
    scene: str                                                                      # 장면 파일 이름 (지도 폴더 기준)


def ends(line):
    """Return the two end points (2, 2) of a scene line dict."""
    return np.array([line["p0"], line["p1"]], float)


def load_lot(path):
    """Read a lot map YAML (and the scene YAML it names) into a Lot."""
    path = Path(path)
    spec = yaml.safe_load(path.read_text())
    scene = yaml.safe_load((path.parent / spec["scene"]).read_text())
    lines = {ln["name"]: ln for ln in scene.get("lines", []) if "name" in ln}
    s = scene.get("start", {})
    start = (s.get("x", 0.0), s.get("y", 0.0), math.radians(s.get("yaw_deg", 0.0)))
    if "entry" in spec:                                                             # 입구 화살표 = 출발 자세
        p0, p1 = ends(lines[spec["entry"]])
        start = (float(p0[0]), float(p0[1]), math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    rows = {}
    for name, r in spec["rows"].items():
        divs = [ends(ln) for n, ln in lines.items() if n.startswith(r["dividers"])]
        if len(divs) != len(r["slots"]) + 1:                                        # 칸 n 개 = 나눔 선 n + 1 개
            raise ValueError(f"row {name}: {len(divs)} dividers for {len(r['slots'])} slots")
        rows[name] = Row(name, r["kind"], ends(lines[r["lane"]]), ends(lines[r["curb"]]), divs, list(r["slots"]))
    return Lot(start, rows, spec["scene"])


def travel(row, yaw):
    """Return the unit lane direction (2,) that points the same way as heading yaw."""
    d = row.lane[1] - row.lane[0]
    u = d / np.linalg.norm(d)
    return u if u @ (math.cos(yaw), math.sin(yaw)) >= 0 else -u


def normal_to_curb(row, u):
    """Return the unit normal (2,) of the lane line that points from the lane line to the curb line."""
    n = np.array([-u[1], u[0]])                                                     # 진행 왼쪽
    return n if n @ (row.curb.mean(0) - row.lane.mean(0)) > 0 else -n


def side(row, u):
    """Return the slot side seen while driving along u: +1 right, -1 left (slot_search slot_side)."""
    n = normal_to_curb(row, u)
    return 1 if u[0] * n[1] - u[1] * n[0] < 0 else -1                              # 외적 < 0 = 오른쪽


def stations(row, u):
    """Return the divider positions along u (sorted, m), measured from lane end point 0."""
    return sorted(float(u @ (d.mean(0) - row.lane[0])) for d in row.divs)


def slot_size(row, u):
    """Return (length, width) of the row slots: mean divider spacing and lane-to-curb distance (line centers)."""
    s = stations(row, u)
    return float(np.mean(np.diff(s))), float(normal_to_curb(row, u) @ (row.curb.mean(0) - row.lane.mean(0)))


def search_start(row, yaw, offset, lead):
    """Return the search start pose (x, y, yaw): lead before the first divider, offset from the lane (robot side)."""
    u = travel(row, yaw)
    p = row.lane[0] + u * (stations(row, u)[0] - lead) - normal_to_curb(row, u) * offset
    return float(p[0]), float(p[1]), math.atan2(u[1], u[0])


def search_span(row, yaw, lead):
    """Return the drive length from the search start to the last divider (m), the search distance limit."""
    s = stations(row, travel(row, yaw))
    return s[-1] - s[0] + lead


def slot_center(row, yaw, name):
    """Return the center pose (x, y, yaw) of slot name; yaw = travel direction (evaluation truth)."""
    u = travel(row, yaw)
    s = stations(row, u)
    k = row.slots.index(name)
    n = normal_to_curb(row, u)
    p = row.lane[0] + u * (s[k] + s[k + 1]) / 2 + n * slot_size(row, u)[1] / 2
    return float(p[0]), float(p[1]), math.atan2(u[1], u[0])
