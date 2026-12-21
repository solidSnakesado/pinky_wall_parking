"""tools/learn/look/look_lidar.py - 라이다가 실제로 찍는 점 (광선 쏘기) 과 그 점을 그림에 넣기

역할: 12-18 시뮬 녹화 확인에서 학습 그림과 실제 스캔 그림이 달랐다 (학습 = 칸 길이의 곧은 면만, 실제 = 벽·기둥·뒤쪽
      줄까지 보이는 면의 점). 그래서 학습 그림도 스캔과 같은 방법으로 만든다.
      - cast: 로봇 자리에서 광선을 고르게 쏘아 가장 먼저 닿는 물체 면의 점 (네모 상자 / 둥근 물체, 가려진 것은
        안 찍힘, 거리 밖은 없음)
      - Hits.hit: 점의 칸 + 차로 반대쪽으로 face 두께를 라이다 그림에 넣음 (HIT). 학습 (look_view.Mosaic) 과
        녹화 (look_floor.Floor) 가 같은 함수를 쓴다 = 두 그림의 꼴이 같음
      - 빛이 지나간 빈 곳 (SWEPT, 12-20 r07): 로봇 -> 점 선분의 칸 (맞은 칸 앞까지, 주행 ray_seen.RaySeen 과
        같은 꼴). 전에는 물체 점만 그려 "비어 있음" 과 "못 봄" 이 그림에서 같았음 -> 정답 (look_rows.known) 이
        카메라 선만으로 본 칸을 정해, 규칙이 라이다로 아는 U 턴 P1 을 모름 = 직진으로 가르침
좌표: 차로 좌표 (look_scene). 점은 로봇 기준 (앞 +x, 왼쪽 +y).
실행: 라이브러리 (look_view.py, look_floor.py)
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 배열

HIT, SWEPT = 255, 96  # 라이다 그림 값: 물체 점, 빛이 지나간 빈 곳 (0 = 못 봄)


def cast(objects, x, y, oc):
    """Return the lidar hits (N, 2, robot frame, heading along the lane) from (x, y)
    on the standing objects: the nearest face on each ray within the lidar range.
    """
    a = np.arange(oc['lidar_rays']) * (2 * np.pi / oc['lidar_rays'])
    dx, dy, best = np.cos(a), np.sin(a), np.full(len(a), np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        for o in objects:
            x0, x1, y0, y1 = o.get('scan', o['box'])  # 라이다 높이에서 찍히는 부분
            if o.get('round'):  # 상자에 들어가는 원
                cx, cy, r = (
                    (x0 + x1) / 2 - x,
                    (y0 + y1) / 2 - y,
                    min(x1 - x0, y1 - y0) / 2,
                )
                b = dx * cx + dy * cy
                t = b - np.sqrt(b * b - (cx * cx + cy * cy - r * r))
            else:
                tx = np.sort(np.stack([(x0 - x) / dx, (x1 - x) / dx]), axis=0)
                ty = np.sort(np.stack([(y0 - y) / dy, (y1 - y) / dy]), axis=0)
                t = np.maximum(tx[0], ty[0])
                t = np.where(t <= np.minimum(tx[1], ty[1]), t, np.inf)
            best = np.where((t > 0.0) & (t < best), t, best)
    ok = best <= oc['lidar_range']
    return np.column_stack([best[ok] * dx[ok], best[ok] * dy[ok]])


class Hits:
    """Lidar picture of a floor grid (needs x0, c, nx, ny, v, oc, lidar)."""

    def index(self, x, y):
        """Return (row, column) picture indices of lane points and an inside mask."""
        j = np.floor((np.asarray(x) - self.x0) / self.c).astype(int)
        i = np.floor((np.asarray(y) + self.v.g['side']) / self.c).astype(int)
        return i, j, (j >= 0) & (j < self.nx) & (i >= 0) & (i < self.ny)

    def hit(self, pts, pose):
        """Mark lidar points (N, 2, robot frame) within the lidar range, each with the
        face thickness away from the lane centre (HIT), and the cells their rays passed
        on the way (SWEPT, up to the cell before the point; a HIT stays).
        """
        x, y, a = pose
        r = np.hypot(pts[:, 0], pts[:, 1])
        pts, r = pts[r <= self.oc['lidar_range']], r[r <= self.oc['lidar_range']]
        lx = x + pts[:, 0] * np.cos(a) - pts[:, 1] * np.sin(a)
        ly = y + pts[:, 0] * np.sin(a) + pts[:, 1] * np.cos(a)
        k = np.arange(0.0, self.oc['lidar_range'], self.c)  # 빛 위 거리
        keep = k[None, :] < r[:, None] - self.c  # 맞은 칸 앞까지
        f = k[None, :] / np.maximum(r[:, None], self.c)
        i, j, ok = self.index(
            (x + (lx - x)[:, None] * f)[keep], (y + (ly - y)[:, None] * f)[keep]
        )
        self.lidar[i[ok], j[ok]] = np.maximum(self.lidar[i[ok], j[ok]], SWEPT)
        for d in np.arange(0.0, self.oc['face'], self.c):
            i, j, ok = self.index(lx, ly + np.sign(ly) * d)
            self.lidar[i[ok], j[ok]] = HIT
