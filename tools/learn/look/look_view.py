"""tools/learn/look/look_view.py - 달리며 본 바닥을 이어 붙인 그림 (지나온 곳 + 앞) 과 모델이 보는 창

역할: 빠른 환경 (look_env.py) 의 눈. 영상을 한 장씩 그리는 대신, 차로 전체 바닥을 한 번 그려 두고 로봇이 갈
      때마다 카메라 시야에 들어온 칸만 드러낸다 (MuJoCo·카메라 영상 없이 초당 수백 걸음).
      - 시야 = 실물 카메라 파일로 계산: 로봇 앞 near~far, 영상 안에 들어오는 바닥 칸 (가까울수록 좁음)
      - 물체 = 세워진 상자: 카메라에서 바닥 칸까지의 시선이 상자를 지나면 그 칸은 물체 색 (뒤 바닥을 가림)
      - 먼 곳 = 픽셀 한 줄이 덮는 앞뒤 거리 (camera row_depth) 만큼 번짐. 칸마다 가장 가까이서 본 거리의
        단계 (blur_at) 그림을 씀 = 다가가면 선명해짐
      - 라이다 그림 = 광선을 쏘아 실제로 찍히는 점 (look_lidar: 보이는 면만, 벽·기둥·뒤쪽 줄 포함)
      모델이 보는 창 = 로봇 뒤 back ~ 앞 ahead, 차로 기준 좌우 side: [바닥 밝기, 본 칸, 라이다 (물체 점·빛 지나감)] 3 장.
      지나온 바닥이 창에 남아 있으므로 "아까 저쪽에서 선을 봤다" 가 그림으로 기억된다.
좌표: 차로 좌표 (look_scene). 그림 행 = y (아래 행이 오른쪽), 열 = x (오른쪽 열이 앞).
실행: 라이브러리 (look_env.py, test_look_scene.py)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
from dataclasses import replace  # 줄 하나의 선만 가진 장면

# --- 외부 라이브러리 ---------------------------------------------------------------
import cv2  # 번짐
import numpy as np  # 배열
from look_lidar import Hits, cast  # 라이다 점
from look_scene import SIDES  # 쪽
from pinky_wall_parking_vision.camera_model import load_camera  # 실물 카메라
from synth_scene import object_gray, see_object, shade, uni  # 바닥·물체


class View:
    """Camera footprint on the floor grid (fixed per camera file)."""

    def __init__(self, cam_file, grid):
        self.cam, self.g, c = load_camera(cam_file), grid, grid['cell']
        xs = np.arange(grid['view']['near'], grid['view']['far'], c) + c / 2
        ys = np.arange(-grid['side'], grid['side'], c) + c / 2
        gx, gy = (a.ravel() for a in np.meshgrid(xs, ys))
        px, ok = self.cam.pixel(np.column_stack([gx, gy]))
        w, h = self.cam.size
        ok &= (
            (px[:, 0] >= 0)
            & (px[:, 0] <= w - 1)
            & (px[:, 1] >= 0)
            & (px[:, 1] <= h - 1)
        )
        self.dx, self.dy = gx[ok], gy[ok]  # 시야 안 바닥 칸 (로봇 기준 m)
        self.level = np.searchsorted(grid['blur_at'], self.dx).clip(
            0, len(grid['blur_at']) - 1
        )  # 칸마다 번짐 단계
        self.sigma = [self.cam.row_depth(d) / c / 2 for d in grid['blur_at']]


class Mosaic(Hits):
    """Floor of one lane revealed as the robot drives (one episode)."""

    def __init__(self, view, lane, cfg, rng):
        self.v, self.lane, self.rng = view, lane, rng
        g = self.size(cfg['grid'], lane.length, cfg['lane']['back'][1])
        xs = self.x0 + (np.arange(self.nx) + 0.5) * self.c
        ys = -g['side'] + (np.arange(self.ny) + 0.5) * self.c
        self.X, self.Y = np.meshgrid(xs, ys)
        im, sc = cfg['synth']['image'], lane.scene
        light, _ = shade(replace(sc, lines=[], floor=1.0), self.X, self.Y)  # 조명만
        line = self.cover(sc.lines, g['fine'])  # 칸마다 선이 덮은 비율 (0~1)
        floor = light * (sc.floor + (sc.line_gray - sc.floor) * line)
        floor = (floor * uni(rng, im['gain'])).astype(np.float32)
        self.levels = [  # 앞뒤 (x) 로만 번짐: 멀리서 본 그림
            cv2.GaussianBlur(floor, (0, 0), sigmaX=max(s, 0.1), sigmaY=0.1)
            for s in view.sigma
        ]
        self.noise = uni(rng, im['noise_sd'])
        self.gray = np.zeros((self.ny, self.nx), np.uint8)
        self.best = np.full(
            (self.ny, self.nx), np.inf, np.float32
        )  # 가장 가까이서 본 거리
        self.clear = np.zeros(
            (self.ny, self.nx), bool
        )  # 바닥이 직접 보인 칸 (물체 아님)
        self.lidar = np.zeros((self.ny, self.nx), np.uint8)
        self.scans = []  # 라이다를 쏜 자리 (look_rows.lidar_free: 칸이 거리 안인지)
        self.masks = {  # 줄마다 그 줄 선의 칸 (정답 판단: 보인 줄인지)
            s: self.cover(r.lines, g['fine']) >= g['line_cover']
            for s, r in lane.rows.items()
            if r
        }
        self.oc = cfg['object']

    def size(self, g, length, back):
        """Set the picture size of a lane of this length entered from up to back
        before its start, and return the grid config.
        """
        self.c, self.x0 = g['cell'], -g['window']['back'] - back  # x0 = 첫 열의 x
        span = g['window']['back'] + g['window']['ahead']
        self.nx = int(round((length + back + span) / self.c))
        self.w, self.ny = int(round(span / self.c)), int(round(2 * g['side'] / self.c))
        return g

    def cover(self, lines, fine):
        """Return the share (0..1) of each cell covered by the lines (width = the
        scene line width), drawn fine times finer and averaged.
        """
        k, w = fine / self.c, self.lane.scene.line_w / 2
        img = np.zeros((self.ny * fine, self.nx * fine), np.uint8)
        for a, b in lines:
            a, b = np.array(a, float), np.array(b, float)
            e = (b - a) / np.linalg.norm(b - a)
            n = np.array([-e[1], e[0]])
            box = np.array(
                [
                    a - e * w - n * w,
                    b + e * w - n * w,
                    b + e * w + n * w,
                    a - e * w + n * w,
                ]
            )
            box = (box - (self.x0, -self.v.g['side'])) * k
            cv2.fillConvexPoly(img, np.round(box * 16).astype(np.int32), 1, shift=4)
        return cv2.resize(
            img.astype(np.float32), (self.nx, self.ny), interpolation=cv2.INTER_AREA
        )

    def cells(self, x, y, a=0.0):
        """Return (row, column) indices of the view cells from the robot at (x, y)
        heading a (rad from the lane direction), with their view distance and blur
        level, inside the picture.
        """
        ca, sa, v = np.cos(a), np.sin(a), self.v
        j = np.floor((x + v.dx * ca - v.dy * sa - self.x0) / self.c).astype(int)
        i = np.floor((y + v.dx * sa + v.dy * ca + v.g['side']) / self.c).astype(int)
        ok = (j >= 0) & (j < self.nx) & (i >= 0) & (i < self.ny)
        return i[ok], j[ok], self.v.dx[ok], self.v.level[ok]

    def look(self, x, y, a=0.0):
        """Reveal the floor cells the camera sees from (x, y) heading a (0 = along the
        lane; turning in, 12-19): a cell is redrawn only when seen from nearer.
        """
        i, j, dist, level = self.cells(x, y, a)
        near = dist < self.best[i, j]
        i, j, dist, level = i[near], j[near], dist[near], level[near]
        if not len(i):
            return
        sc, (cx, cy, cz) = self.lane.scene, self.v.cam.pos
        fx, fy = self.X[i, j], self.Y[i, j]
        eye = (x + cx * np.cos(a) - cy * np.sin(a), y + cx * np.sin(a) + cy * np.cos(a))
        idx, hx, hy = see_object(sc, (*eye, cz), fx, fy)
        val = np.choose(level, [lv[i, j] for lv in self.levels])
        val = np.where(idx >= 0, object_gray(sc, idx, hx, hy), val)
        val = val + self.rng.normal(0.0, self.noise, len(val))
        self.gray[i, j] = np.clip(val, 0, 255).astype(np.uint8)
        self.best[i, j], self.clear[i, j] = dist, idx < 0

    def scan(self, x, y):
        """Mark what the lidar sees from (x, y) heading along the lane."""
        self.scan_points(cast(self.lane.scene.objects, x, y, self.oc), (x, y, 0.0))

    def scan_points(self, pts, pose):
        """Mark lidar points (robot frame) seen from pose (look_sim_data: recorded)."""
        self.hit(pts, pose)
        self.scans.append(tuple(pose[:2]))

    def seen_cells(self, side):
        """Return how many line cells of the row on side the camera saw directly."""
        m = self.masks.get(side)
        return 0 if m is None else int(np.count_nonzero(m & self.clear))

    def seen_to(self, side):
        """Return the farthest x of the row line cells seen on side (-inf if none)."""
        m = self.masks.get(side)
        m = None if m is None else self.X[m & self.clear]
        return -np.inf if m is None or not len(m) else float(m.max()) + self.c / 2

    def window(self, x, dy=0.0):
        """Return the model picture (3, ny, w) uint8 around the robot at x: floor gray,
        seen cells, lidar objects; dy = the picture moved that far sideways (rows
        uncovered are empty, LookEnv.obs).
        """
        j = int(round((x - self.v.g['window']['back'] - self.x0) / self.c))
        j = min(max(j, 0), self.nx - self.w)
        cols = slice(j, j + self.w)
        seen = (np.isfinite(self.best[:, cols]) * 255).astype(np.uint8)
        pic = np.stack([self.gray[:, cols], seen, self.lidar[:, cols]])
        k = int(round(dy / self.c))
        pic = np.roll(pic, k, axis=1)
        if k > 0:  # 밀려 드러난 줄 = 빔
            pic[:, :k] = 0
        elif k < 0:
            pic[:, k:] = 0
        return pic


def shape(cfg):
    """Return (channels, rows, columns) of the model picture for the config."""
    g = cfg['grid']
    w = int(round((g['window']['back'] + g['window']['ahead']) / g['cell']))
    return 3, int(round(2 * g['side'] / g['cell'])), w


__all__ = ['SIDES', 'Mosaic', 'View', 'shape']
