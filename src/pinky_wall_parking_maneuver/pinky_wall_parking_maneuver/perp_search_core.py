"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/perp_search_core.py

직각 칸 탐색 계산 (3b, ROS 없이)

역할: 직각 칸 줄 앞 차로를 달리는 동안 (주행은 lot_drive 가 지도 길로) 라이다와 카메라로 빈 직각 칸을 찾아
      확정한다. 자세는 모두 탐색 출발 기준 (출발 = 원점, 진행 = +x). 노드는 perp_search_node.
방법: scan  : 스캔 점 -> LidarView (모양 무관 물체 격자 + 원통 = 핑키 중심) + RaySeen (빛이 지나간 격자)
      image : LineMap.add (영상, 자세, 라이다가 본 물체 자리 가림) -> 지도 선 -> perp_find.find_perp
              (칸 후보, 라이다 점 없음 + 빛이 칸 가운데를 지나감 (ray_seen) = 빈 칸) -> 빈 칸 중
              진행 방향 첫 칸 (다 지나친 칸 제외) -> 최근 confirm_k 개가 모두 평균에서 confirm_tol
              안이면 확정 (평행 탐색과 같은 확정 규칙)
              나눔 선은 카메라가 넣는 먼 곳까지 씀 (LineMap.lines): 직각 칸 입구는 차로 옆이라 믿을 거리 (sure)
              안에서는 보이지 않음. 먼 곳도 한 줄 오차 <= confirm_tol 인 거리까지만 지도에 들어감
      entrance: 후보들의 입구 (q0) 와 나눔 선 방향으로 칸 입구 선 (perp_find.entrance) -> 노드가
              odom 으로 바꿔 알림, lot_drive 가 그 선에서 차선 유지 거리로 달림
      goal  : 확정한 confirm_k 개의 평균 칸 (중심, 방향, 깊이 x 폭) + 원통 + 물체 격자 전부 (직각 계획 범위는
              차로 건너편까지)
실행: 라이브러리 (perp_search_node, test_perp_search)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math  # 거리

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 평균
from pinky_wall_parking_vision.line_map import LineMap  # 칸 선 지도

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.occupancy import LidarView  # 물체 격자 누적
from pinky_wall_parking_maneuver.perp_find import (
    dividers,  # 칸 쪽 나눔 선 (기록)
    entrance,  # 칸 입구 선 (탐색 주행 바로잡기)
    find_perp,  # 직각 칸 후보
)
from pinky_wall_parking_maneuver.ray_seen import RaySeen  # 빛이 지나간 곳


class PerpSearchCore:
    """One perpendicular search run: p = parameters (confirm_k, confirm_tol,
    camera_file, slot_side), fp = FusionParams, op = ObsParams, size = (depth, width).
    """

    def __init__(self, p, fp, op, size):
        self.p, self.fp, self.op, self.size = p, fp, op, size
        self.track = LidarView(op)
        self.rays = RaySeen(self.track.cell, self.track.max_range)  # 같은 격자·거리
        self.map = LineMap.with_camera(p['camera_file'], p['confirm_tol'])
        self.hits, self.scans, self.end, self.last = [], 0, None, {}
        self.log, self.lines, self.cands, self.entrance = [], [], [], None

    def scan(self, pts, robot, sensor_xy):
        """Add scan points (lidar at sensor_xy); no guard here (lot_drive watches the
        front on the map road). Return None.
        """
        self.track.update(pts, sensor_xy)
        self.rays.update(pts, sensor_xy)
        self.scans += 1
        return None

    def image(self, rgb, robot, now):
        """Process one image taken at robot pose (search frame); return True when the
        slot is confirmed.
        """
        self.log = []
        self.map.add(rgb, robot, self.track.occluders(robot))
        self.lines = self.map.lines()
        depth, width = self.size
        self.cands = find_perp(
            self.lines,
            self.p['slot_side'],
            width,
            depth,
            self.fp,
            self.track.occupied(),
            lambda xy: self.rays.seen(xy) >= self.track.min_hits,  # 물체와 같은 장 수
        )
        self.entrance = entrance(self.lines, self.cands, self.p['slot_side'], self.fp)
        best = next(
            (c for c in self.cands if c.free and c.x1 > robot[0]), None
        )  # 진행 방향 첫 빈 칸 (다 지나친 칸 제외)
        self.last = {
            'cands': len(self.cands),
            'free': sum(c.free for c in self.cands),
            'best': None if best is None else [round(best.cx, 4), round(best.cy, 4)],
            'divs': [  # 칸 쪽 나눔 선 (x, 입구 끝, 뒤 끝) = 칸 후보의 근거 (기록)
                [round(v, 3) for v in d]
                for d in dividers(self.lines, self.p['slot_side'], self.fp)
            ],
        }
        if best is None:
            return False
        self.hits = (self.hits + [best])[-self.p['confirm_k'] :]
        mx, my = np.mean([h.cx for h in self.hits]), np.mean([h.cy for h in self.hits])
        spread = max(math.hypot(h.cx - mx, h.cy - my) for h in self.hits)
        self.last.update(hits=len(self.hits), spread=round(spread, 4))
        self.log.append(
            f'perp candidate ({best.cx:.3f}, {best.cy:.3f}) entrance '
            f'{best.q0 * 1000:.0f} mm, dividers {best.x0:.3f} / {best.x1:.3f} '
            f'[{len(self.hits)}, spread {spread * 1000:.1f} mm]'
        )
        return len(self.hits) >= self.p['confirm_k'] and spread <= self.p['confirm_tol']

    def goal(self):
        """Return the confirmed slot: pose (cx, cy, yaw), size (depth, width), pucks,
        all object cells (the perpendicular plan area reaches across the lane).
        """
        h = self.hits
        cx, cy = float(np.mean([s.cx for s in h])), float(np.mean([s.cy for s in h]))
        occ = [(float(x), float(y)) for x, y in self.track.occupied()]
        return (cx, cy, h[-1].yaw), self.size, self.track.pucks(), occ
