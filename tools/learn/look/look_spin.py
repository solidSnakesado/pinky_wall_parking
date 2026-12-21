"""tools/learn/look/look_spin.py - 모델 행동 "왼쪽 보기 / 오른쪽 보기" 흉내 (사용자 12-19 승인)

역할: 주행 (lot_brain_look) 과 같은 뜻: 그 자리에서 고개 돌리듯 그쪽으로 SWEEP (90 도) 까지 돌며 SHOTS (30 도)
      마다 바닥을 보고 처음 방향으로 돌아옴. 카메라 화각 (약 50 도) 이 30 도보다 넓어 들른 방향 사이도 덮음.
      걸린 시간 = 주행과 같은 돌기 빠르기 (탐색 속도 / 최소 회전 반경, lot_brain_look.spin_time).
      움직이지 않음 (자리·차로 옆 자리 그대로, 돌아 들어오는 자리도 그대로 = 보기 뒤 다시 고름).
      못 함 (감점 + 직진, 돌아 들어오는 자리는 차로 가운데로 = look_env.cannot):
      - 몸 모서리가 도는 원 + guard_gap 안에 라이다가 찍는 점 (장면 물체·벽, look_lidar.cast)
      - 같은 자리 (그림 한 칸 안) 에서 같은 쪽을 이미 봄 (같은 그림 되풀이 = 맴돎)
실행: 라이브러리 (look_turn.py -> look_env.py, look_oracle.py)
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 거리
from look_lidar import cast  # 라이다 점
from pinky_wall_parking_maneuver.lot_brain_look import (  # 주행과 같은 보기
    SHOTS,
    SWEEP,
    spin_time,
    sweep_r,
)
from pinky_wall_parking_maneuver.obstacles import ObsParams  # 몸 크기
from pinky_wall_parking_maneuver.search_params import DEFAULTS  # 탐색 속도, 여유

ROOM = sweep_r(ObsParams()) + DEFAULTS['guard_gap']  # 도는 원 + 여유 (m)


class LookSpin:
    """Look to a side turning in place (mixin of TurnIn / LookEnv)."""

    def spin_reset(self):
        self.looked, self.looks = [], 0  # 본 (쪽, x, y), 보기 횟수 (평가용)

    def heading(self):
        """Return the heading now (rad from the lane direction)."""
        return -self.turn * np.pi / 2 if self.turn else 0.0

    def looked_near(self, side, r=None):
        """Return True if side was looked at within r (m; None = a picture cell)."""
        r = self.cfg['grid']['cell'] if r is None else r
        return any(
            s == side and np.hypot(x - self.x, y - self.y) < r
            for s, x, y in self.looked
        )

    def spin_to(self, row, k):
        """Return the turn side (+1 = left, counter-clockwise) that brings the camera
        toward slot k of row (its entrance middle): at the lane both rows lie beside,
        turning in (look_turn) they lie ahead of the lane x.
        """
        dx = row.slot_x(k) + row.pitch / 2 - self.x
        dy = row.side * row.ent - self.y
        return (
            1
            if np.remainder(np.arctan2(dy, dx) - self.heading(), 2 * np.pi) < np.pi
            else -1
        )

    def spin_room(self):
        """Return the room (m) between the turning body and the nearest lidar hit."""
        pts = cast(self.lane.scene.objects, self.x, self.y, self.cfg['object'])
        near = np.hypot(*np.asarray(pts, float).reshape(-1, 2).T)
        return (near.min() if len(near) else np.inf) - ROOM

    def spin(self, side):
        """Look to side (+1 left) from here (file header)."""
        if self.looked_near(side) or self.spin_room() <= 0.0:
            return self.cannot()
        self.looked.append((side, self.x, self.y))
        self.looks += 1
        a0 = self.heading()
        for k in range(1, SHOTS + 1):
            self.see(self.x, self.y, a0 + side * SWEEP * k / SHOTS)
        self.t += spin_time(self.cp, DEFAULTS['cruise_v'])
        return self.obs(), 0.0, False, False, {'look': side}
