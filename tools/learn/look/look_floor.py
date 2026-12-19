"""tools/learn/look/look_floor.py - 녹화 영상 (시뮬·실물) 으로 만드는 모델 입력 그림

역할: 학습은 합성 바닥 그림 (look_view.Mosaic) 으로만 했다. 같은 꼴의 그림을 진짜 카메라 영상과 라이다 스캔에서
      만들어, 학습한 모델이 영상에서도 같은 선택을 하는지 볼 수 있게 한다 (look_bag.py).
      - 바닥 밝기 = 영상 한 장마다 카메라 시야의 바닥 칸 (look_view.View) 자리의 화소 값. 칸마다 가장 가까이서
        본 값이 남는다 (Mosaic.look 과 같은 규칙). 로봇이 차로와 비스듬해도 그 방향대로 놓는다
      - 라이다 = 스캔 점을 학습 그림과 같은 함수 (look_lidar.Hits.hit, Mosaic 에서 물려받음) 로 넣음
      - 창 (window) 은 Mosaic 것을 그대로 씀 = 모델이 받는 모양이 학습 때와 같음
좌표: 차로 좌표 (look_scene: 차로 시작이 원점, 진행 방향 +x, 왼쪽 +y). 자세 = (x, y, 차로 방향과의 각 rad).
실행: 라이브러리 (look_bag.py, test_look_bag.py)
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 배열
from look_view import Mosaic  # 그림 크기, 창


class Floor(Mosaic):
    """Floor picture of one lane built from recorded camera images and lidar scans."""

    def __init__(self, view, length, cfg):
        self.v, self.oc = view, cfg['object']
        self.size(cfg['grid'], length, cfg['lane']['back'][1])
        self.gray = np.zeros((self.ny, self.nx), np.uint8)
        self.best = np.full((self.ny, self.nx), np.inf, np.float32)
        self.lidar = np.zeros((self.ny, self.nx), np.uint8)
        px, _ = view.cam.pixel(np.column_stack([view.dx, view.dy]))
        self.pu, self.pv = np.round(px).astype(int).T  # 시야 칸마다 화소 (편 영상)

    def see(self, img, pose):
        """Put one gray camera image (distortion removed) taken at the lane pose into
        the picture: a cell changes only when seen from nearer than before.
        """
        x, y, a = pose
        dx, dy = self.v.dx, self.v.dy
        i, j, ok = self.index(
            x + dx * np.cos(a) - dy * np.sin(a), y + dx * np.sin(a) + dy * np.cos(a)
        )
        ok[ok] = dx[ok] < self.best[i[ok], j[ok]]
        self.gray[i[ok], j[ok]] = img[self.pv[ok], self.pu[ok]]
        self.best[i[ok], j[ok]] = dx[ok]
