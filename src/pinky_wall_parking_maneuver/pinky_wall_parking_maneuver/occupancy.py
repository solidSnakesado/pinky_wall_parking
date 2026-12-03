"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/occupancy.py - 라이다로 본 것 누적: 이웃 핑키 원통 + 물체가 있는 곳

역할: 스캔마다 받은 점 (고정 좌표, 예 odom) 에서 (1) 홀로 선 원통 (핑키 라이다) 중심을 PuckTrack 에 쌓고,
      (2) 모양과 관계없이 모든 점을 격자 (cell) 에 쌓아 "물체가 있는 곳" 을 기억한다. ROS 미사용.
방법: 점유 격자 (occupancy grid) 의 단순형. 스캔 한 장에서 같은 격자는 한 번만 세고, min_hits 장 이상에서 맞은 격자만
      물체로 인정 (잡음 한두 점 제외). 라이다에서 max_range 밖의 점은 쓰지 않음 (먼 벽은 칸 판단에 필요 없음).
      빈 곳을 지나간 광선으로 격자를 지우지는 않음 (탐색 주행은 몇 초, 물체는 서 있다고 봄).
      원통 = 원 맞춤 (fit_puck) 통과 + 라이다 max_range 안 + 홀로 섬 (스캔 순서로 앞뒤 묶음의 가장 가까운 점이 alone 보다 멂).
      점 2 개짜리 조각은 원 맞춤을 늘 통과하므로, 상자·벽의 조각 (바로 옆에 같은 물체의 점이 이어짐) 을 이 조건으로 뺌.
      핑키는 차체가 스캔 면보다 낮아 원통 주변에 다른 점이 없음
      occluders = 물체 격자 중 로봇 앞쪽 것을 로봇 기준 상자 (격자 크기, 높이 tall) 로: 카메라 선 지도에서 물체와 그 뒤
      (가려진 바닥) 를 빼는 데 씀 (line_slot.occluder_mask). 물체 높이는 모르므로 화면 위 끝까지 가리는 값
한계: 핑키 원통 alone 안에 벽·다른 물체가 있으면 원통으로 보지 않음 (그 칸은 물체가 있는 곳으로는 남음).
      라이다 스캔 높이 (바닥에서 약 125 mm) 보다 낮은 물체, 라이다 빛을 돌려보내지 않는 면은 보이지 않음
실행: 라이브러리 (slot_search_node 가 사용, slot_fusion.fuse 의 occ 로 넘김)
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np                                                                  # 점 배열

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.obstacles import cluster                           # 점 묶음
from pinky_wall_parking_maneuver.obstacles import fit_puck                          # 원 맞춤
from pinky_wall_parking_maneuver.obstacles import PuckTrack                         # 원통 누적


class LidarView:
    """Accumulate puck centers and occupied cells from scan points in a fixed frame."""

    def __init__(self, op, cell=0.01, min_hits=3, max_range=1.2, alone=0.10):
        self.op, self.cell, self.min_hits, self.max_range, self.alone = op, cell, min_hits, max_range, alone
        self.track, self.count = PuckTrack(op), {}                                  # 원통 누적, 격자 -> 맞은 장 수

    def update(self, pts, sensor):
        """Add one scan: pts (Nx2, scan order) seen from the lidar at sensor (x, y)."""
        pts = np.atleast_2d(np.asarray(pts, dtype=float)).reshape(-1, 2)
        self.track.update(self.lone_pucks(pts, np.asarray(sensor, dtype=float)))
        near = pts[np.linalg.norm(pts - np.asarray(sensor, dtype=float), axis=1) <= self.max_range]
        for key in {tuple(k) for k in np.floor(near / self.cell).astype(int).tolist()}:
            self.count[key] = self.count.get(key, 0) + 1

    def lone_pucks(self, pts, sensor):
        """Return centers of clusters that fit a puck, are within max_range and stand alone in scan order."""
        groups, centers = cluster(pts, self.op.gap), []
        for i, g in enumerate(groups):
            fit = fit_puck(g, sensor, self.op)
            if fit is None or np.linalg.norm(fit[0] - sensor) > self.max_range:
                continue
            side = [groups[i - 1][-1] - g[0], groups[(i + 1) % len(groups)][0] - g[-1]] if len(groups) > 1 else []
            if all(np.linalg.norm(d) > self.alone for d in side):
                centers.append(fit[0])
        return centers

    def pucks(self, min_hits=3):
        """Return the median centers of pucks seen at least min_hits times."""
        return self.track.pucks(min_hits)

    def occupied(self):
        """Return the centers (Nx2) of cells hit in at least min_hits scans."""
        keys = [k for k, n in self.count.items() if n >= self.min_hits]
        return (np.array(keys, dtype=float) + 0.5) * self.cell if keys else np.zeros((0, 2))

    def occluders(self, pose, tall=1.0):
        """Return boxes (x, y, yaw, hl, hw, height) in the robot frame at pose for occupied cells ahead of the robot."""
        occ, (c, s), half = self.occupied() - pose[:2], (np.cos(pose[2]), np.sin(pose[2])), self.cell / 2
        x, y = occ @ (c, s), occ @ (-s, c)                                          # 로봇 기준 (앞, 왼쪽)
        return [(float(a), float(b), -pose[2], half, half, tall) for a, b in zip(x, y) if a > 0.0]
