"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/obstacles.py

라이다 장애물 (핑키 퍼크 -> OBB) 과 충돌 검사

역할: 라이다 점에서 다른 핑키를 찾아 차체 크기의 장애물로 바꾸고, 내 로봇 자세가 장애물과 겹치는지 판정한다. ROS 미사용.
방법: 라이다 높이 (약 97 mm) 에서 다른 핑키는 라이다 퍼크 (반지름 25 mm) 의 원호로만 보인다 (시뮬 scan_shape_check: 점 2~6
      개). 퍼크 중심 = 차체 중심 (base_footprint x -17 mm). 그래서 점 묶음에 반지름 고정 원을 맞춰 중심을 구하고,
      방향을 알면 그 방향의 상자 (OBB), 모르면 상자가 어느 방향이든 들어가는 원 (반 대각선 80.7 mm + 여유) 으로 둔다.
      충돌: 상자-상자 = SAT (두 상자 축 4 개에 투영해 겹침), 상자-원 = 상자 안 최근접점 거리, 상자-점 = 상자 좌표로 범위 비교.
실행: 라이브러리 (경로 계획, 단위 시험에서 호출).
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math  # 삼각 함수
from dataclasses import dataclass, field  # 파라미터 묶음

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 점 배열


# ==================================================================================
# 파라미터
# ==================================================================================
@dataclass
class ObsParams:
    puck_r: float = 0.025  # 라이다 퍼크 반지름 (m, 시뮬 측정 25.0 mm)
    gap: float = 0.02  # 이웃 점 거리 한도 (m, 묶음 나누기)
    max_span: float = 0.055  # 묶음 폭 한도 (m, 퍼크 지름 + 여유)
    max_resid: float = 0.003  # 원 맞춤 잔차 한도 (m, RMS)
    body_x: tuple = (-0.076, 0.042)  # 핑키 외곽 x (base_footprint 기준, m)
    body_w: float = 0.055  # 핑키 외곽 반폭 (m)
    margin: float = 0.01  # 장애물 여유 (m)
    track_n: int = 15  # 퍼크 중심 누적 개수
    assoc: float = 0.05  # 같은 퍼크로 볼 거리 (m)


def body_half(p):
    """Return the half length, half width and center x offset of a Pinky body."""
    return (p.body_x[1] - p.body_x[0]) / 2, p.body_w, (p.body_x[0] + p.body_x[1]) / 2


# ==================================================================================
# 상자 (OBB)
# ==================================================================================
@dataclass
class Obb:
    cx: float  # 중심 x (m)
    cy: float  # 중심 y (m)
    yaw: float  # 방향 (rad)
    hl: float  # 반길이 (m)
    hw: float  # 반폭 (m)

    def axes(self):
        """Return the unit length and width axes."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)  # 방향 성분
        return np.array([c, s]), np.array([-s, c])

    def corners(self):
        """Return the 4 corners as a 4x2 array."""
        u, v = self.axes()  # 축
        c = np.array([self.cx, self.cy])  # 중심
        return np.array(
            [
                c + a * self.hl * u + b * self.hw * v
                for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))
            ]
        )

    def local(self, pts):
        """Return points (Nx2) in the box frame."""
        u, v = self.axes()  # 축
        d = np.atleast_2d(pts) - [self.cx, self.cy]  # 중심 기준
        return np.column_stack([d @ u, d @ v])


def robot_obb(pose, p, extra=0.0):
    """Return the box of a Pinky whose base_footprint is at pose (x, y, yaw)."""
    hl, hw, off = body_half(p)  # 차체 치수
    x, y, yaw = pose  # 자세
    return Obb(
        x + off * math.cos(yaw), y + off * math.sin(yaw), yaw, hl + extra, hw + extra
    )


def pinky_obstacle(center, yaw, p):
    """Return an Obb (yaw known) or a (center, radius) circle (yaw None) around a puck
    center.
    """
    hl, hw, _ = body_half(p)  # 차체 치수
    if yaw is None:
        return (np.asarray(center, dtype=float), math.hypot(hl, hw) + p.margin)
    return Obb(center[0], center[1], yaw, hl + p.margin, hw + p.margin)


# ==================================================================================
# 충돌 검사
# ==================================================================================
def obb_overlap(a, b):
    """Return True if two boxes overlap or touch (SAT on the 4 box axes)."""
    ca, cb = a.corners(), b.corners()  # 꼭짓점
    for axis in (*a.axes(), *b.axes()):
        pa, pb = ca @ axis, cb @ axis  # 축 투영
        if pa.max() < pb.min() or pb.max() < pa.min():
            return False  # 분리 축 있음
    return True


def obb_circle_overlap(a, center, r):
    """Return True if a box and a circle overlap or touch."""
    x, y = a.local(center)[0]  # 상자 좌표 중심
    dx = max(abs(x) - a.hl, 0.0)  # 상자 밖 x 거리
    dy = max(abs(y) - a.hw, 0.0)  # 상자 밖 y 거리
    return math.hypot(dx, dy) <= r


def points_in_obb(a, pts):
    """Return True if any point lies inside the box."""
    if len(pts) == 0:
        return False
    q = a.local(pts)  # 상자 좌표
    return bool(np.any((np.abs(q[:, 0]) <= a.hl) & (np.abs(q[:, 1]) <= a.hw)))


@dataclass
class Obstacles:
    boxes: list = field(default_factory=list)  # Obb 목록
    circles: list = field(default_factory=list)  # (중심, 반지름) 목록
    points: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2))
    )  # 그 밖의 점 (벽, 상자)


def pose_collides(pose, obs, p):
    """Return True if a Pinky at pose (x, y, yaw) hits any obstacle (points get the
    margin).
    """
    me = robot_obb(pose, p)  # 내 차체
    if any(obb_overlap(me, b) for b in obs.boxes) or any(
        obb_circle_overlap(me, c, r) for c, r in obs.circles
    ):
        return True
    return points_in_obb(robot_obb(pose, p, p.margin), obs.points)


def sat_hit(r, b):
    """Return True if boxes r and b, each (cx, cy, cos, sin, hl, hw), overlap (scalar
    SAT).
    """
    dx, dy = b[0] - r[0], b[1] - r[1]  # 중심 차
    for c, s in ((r[2], r[3]), (-r[3], r[2]), (b[2], b[3]), (-b[3], b[2])):
        ra = r[4] * abs(c * r[2] + s * r[3]) + r[5] * abs(
            -c * r[3] + s * r[2]
        )  # r 투영 반길이
        rb = b[4] * abs(c * b[2] + s * b[3]) + b[5] * abs(
            -c * b[3] + s * b[2]
        )  # b 투영 반길이
        if abs(dx * c + dy * s) > ra + rb:
            return False  # 분리 축
    return True


def seg_point(p, a, b):
    """Distance from point p to segment ab."""
    ab, ap = b - a, p - a
    t = min(1.0, max(0.0, float(ap @ ab) / max(float(ab @ ab), 1e-12)))
    return float(np.hypot(*(ap - t * ab)))


def obb_distance(a, b):
    """Minimum distance between two boxes (0 if they overlap or touch)."""
    if obb_overlap(a, b):
        return 0.0
    ca, cb = a.corners(), b.corners()
    d = [
        seg_point(p, q[i], q[(i + 1) % 4])
        for p_set, q in ((ca, cb), (cb, ca))
        for p in p_set
        for i in range(4)
    ]
    return min(d)
