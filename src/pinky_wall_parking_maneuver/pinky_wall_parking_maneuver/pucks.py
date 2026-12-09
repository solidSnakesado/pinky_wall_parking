"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/pucks.py

라이다 퍼크 찾기 (점 묶기, 원 맞춤, 중심 누적)

역할: 라이다 점을 간격으로 묶고, 묶음에 퍼크 (반지름 고정 원) 를 맞춰 중심을 찾고, 여러 스캔의 중심을 중앙값으로 누적한다. (obstacles.py
      에서 나눔, 파일 200 줄 규칙)
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 점 배열


# ==================================================================================
# 퍼크 찾기
# ==================================================================================
def cluster(pts, gap):
    """Split points (Nx2, scan order) where neighbours are farther than gap."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))  # 점 배열
    if len(pts) == 0:
        return []
    cut = np.where(np.linalg.norm(np.diff(pts, axis=0), axis=1) > gap)[0] + 1  # 나눌 곳
    groups = np.split(pts, cut)  # 묶음
    if len(groups) > 1 and np.linalg.norm(pts[0] - pts[-1]) <= gap:
        groups = [np.vstack([groups[-1], groups[0]])] + groups[1:-1]  # 한 바퀴 이음
    return groups


def fit_puck(pts, sensor, p):
    """Fit a fixed-radius circle; return (center, rms) or None if it is not a puck."""
    pts = np.asarray(pts, dtype=float)  # 묶음 점
    if len(pts) < 2:
        return None
    span = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))  # 묶음 폭
    if span > p.max_span:
        return None
    m = pts.mean(axis=0)  # 점 평균
    d = m - np.asarray(sensor, dtype=float)  # 센서 -> 점
    c = m + p.puck_r * d / np.linalg.norm(d)  # 초기값: 센서 반대쪽
    for _ in range(20):
        v = pts - c  # 중심 -> 점
        dist = np.linalg.norm(v, axis=1)  # 거리
        J = -v / dist[:, None]  # 잔차 미분
        step = np.linalg.lstsq(J, -(dist - p.puck_r), rcond=None)[0]  # 가우스-뉴턴
        c = c + step
        if np.linalg.norm(step) < 1e-6:
            break
    rms = float(np.sqrt(np.mean((np.linalg.norm(pts - c, axis=1) - p.puck_r) ** 2)))
    if rms > p.max_resid or np.linalg.norm(c - sensor) < np.linalg.norm(d):
        return None  # 원 아님 / 센서 쪽 해
    return c, rms


def split_scan(pts, sensor, p):
    """Return (puck centers, other points) from scan points (Nx2, scan order)."""
    centers, rest = [], []  # 결과
    for g in cluster(pts, p.gap):
        fit = fit_puck(g, sensor, p)  # 원 맞춤
        if fit is None:
            rest.append(g)
        else:
            centers.append(fit[0])
    return centers, (np.vstack(rest) if rest else np.zeros((0, 2)))


class PuckTrack:
    """Median of puck centers over recent scans (fixed frame, e.g. odom)."""

    def __init__(self, p):
        self.p, self.tracks = p, []  # 파라미터, [중심 목록]

    def update(self, centers):
        """Add the puck centers of one scan."""
        for c in (np.asarray(c, dtype=float) for c in centers):
            dist = [
                np.linalg.norm(np.median(t, axis=0) - c) for t in self.tracks
            ]  # 트랙까지 거리
            if dist and min(dist) <= self.p.assoc:
                best = self.tracks[int(np.argmin(dist))]  # 가장 가까운 트랙
                best.append(c)
                del best[: -self.p.track_n]
            else:
                self.tracks.append([c])

    def pucks(self, min_hits=3):
        """Return the median centers of tracks seen at least min_hits times."""
        return [np.median(t, axis=0) for t in self.tracks if len(t) >= min_hits]
