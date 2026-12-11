"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_base.py

주차장 주행 순서의 바탕 (좌표, 판단 기록, 지도 길 따라가기 시작)

역할: LotDrive (lot_drive.py) 가 상속하는 부분. 지도 좌표 <-> odom, 판단 기록 (학습 데이터) 쌓기, 경로를 받아
      지도 길 구간을 시작 (drive), 3b 탐색 길 경로 (search_path). (lot_drive.py 에서 나눔, 파일 200 줄
      규칙) ROS 미사용.
실행: 라이브러리 (lot_drive)
"""

import numpy as np  # 탐색 선

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.car_path import (
    CarParams,  # 회전 반경, 점 간격
    PathFollower,  # 경로 추종
)
from pinky_wall_parking_maneuver.lane_keep import LaneKeep  # 탐색 목표 옆 거리
from pinky_wall_parking_maneuver.lot_perp import search_line  # 3b 탐색 길
from pinky_wall_parking_maneuver.lot_route import (
    forward,  # 전진만 경로
    length,  # 경로 길이
)
from pinky_wall_parking_maneuver.pose_math import (
    compose,  # 자세 곱
    relative,  # 상대 자세
)
from pinky_wall_parking_maneuver.search_params import DEFAULTS  # 탐색 속도

PARK_TYPES = ('parallel', 'front', 'rear')  # 평행 / 직각 전방·후방 (3 단계)
DRIVES = ('ENTER', 'UTURN', 'TO_EXIT', 'PERP_SEARCH')  # 이 노드가 지도 길을 달리는 상태


def rnd(v, k=4):
    return round(float(v), k)


class LotBase:
    """Parking-lot drive sequence base. lot = lot_map.Lot, park_type, lead_max (m), cp =
    CarParams, row = row name (PAR, or N / M / P for front / rear), search = 3b (find
    the perpendicular slot with perp_search; start = where the route reaches the row
    lane, lot_perp.search_line).
    """

    def __init__(self, lot, park_type, lead_max, cp=None, row='PAR', search=False):
        if park_type not in PARK_TYPES:
            raise ValueError(f'park_type must be one of {PARK_TYPES}: {park_type}')
        rows = lot.rows if park_type == 'parallel' else lot.perp  # 평행 / 직각 줄
        if row not in rows:
            raise ValueError(f'row {row} is not a {park_type} row: {sorted(rows)}')
        self.lot, self.park_type, self.lead_max, self.row = (
            lot,
            park_type,
            lead_max,
            row,
        )
        self.cp = cp or CarParams()
        self.offset = LaneKeep(0.0, 0.0).offset  # 탐색이 맞추는 선 옆 거리 (같은 값)
        self.search = bool(search) and park_type != 'parallel'  # 3b 직각 칸 찾기
        line = search_line(lot, lot.perp[row], self.offset) if self.search else None
        self.line = line  # 3b 탐색 길 (출발, 끝, 출구 차로), 입구에서 offset
        self.cruise = DEFAULTS['cruise_v']  # 탐색 속도 (평행 탐색과 같음)
        self.start = self.line[0] if self.search else lot.start  # 지도 출발 자세
        self.state, self.odom0, self.follow = 'IDLE', None, None
        self.route, self.blocked = [], None  # 남은 U 턴 화살표, 앞 물체 (글)
        self.keep = None  # 3b: 본 칸 입구 선 따라가기 (LaneKeep, odom 좌표)
        # 기록·서비스 호출 (노드가 꺼냄)
        self.t = 0.0
        self.pose = None
        self.records = []
        self.calls = []

    # --- 좌표 ---------------------------------------------------------------------
    def to_map(self, odom):
        """Map pose of the robot: map start composed with the odom change since
        begin().
        """
        return compose(self.start, relative(self.odom0, odom))

    def to_odom(self, pose):
        """Odom pose of a map pose."""
        return compose(self.odom0, relative(self.start, pose))

    # --- 기록 ---------------------------------------------------------------------
    def go(self, state, event, **extra):
        self.state = state
        self.record(event, **extra)

    def record(self, event, **extra):
        p = self.pose or self.start
        self.records.append(
            {
                't': rnd(self.t, 3),
                'event': event,
                'state': self.state,
                'park_type': self.park_type,
                'pose': [rnd(p[0]), rnd(p[1]), rnd(p[2])],
                **extra,
            }
        )

    def drive(self, state, event, gears, goal, cp=None, **extra):
        """Start following gears to goal (map) in state (cp: follow parameters, None =
        self.cp), or FAIL if gears is None.
        """
        if gears is None:
            return self.go('FAIL', 'fail', reason=f'{event}: no forward path')
        self.follow = PathFollower(gears, cp or self.cp)
        self.go(
            state,
            event,
            goal=[rnd(v) for v in goal],
            gears=len(gears),
            length=rnd(length(gears)),
            **extra,
        )

    def search_path(self, odom, cp):
        """Return forward gears onto the 3b search line at the nearest reachable point
        (the camera sees the dividers only from it), then along it to its end; or None.
        """
        end = self.line[1]
        u = np.array([np.cos(end[2]), np.sin(end[2])])
        back = float(u @ (np.array(end[:2]) - self.start[:2]))  # 출발 옆 -> 끝 거리
        for k in np.arange(back, 0.0, -cp.step):  # 출발 옆에서 끝 쪽으로
            p = np.array(end[:2]) - u * k
            goal = (float(p[0]), float(p[1]), end[2])
            if gears := forward(odom, self.to_odom(goal), cp):
                rest = forward(self.to_odom(goal), self.to_odom(end), cp)
                return gears + rest if rest else None
        return None

    def keep_entrance(self, ent, odom):
        """3b: follow the seen slot entrance line ent = (x, y, yaw, odom; perp_search)
        at the lane-keep offset from now on (odom alone drifts: start error 3 deg ->
        23 mm at 0.9 m, 12-10 P7_f_2 stopped beside a pillar).
        """
        yaw = ent[2]
        n = np.array([-np.sin(yaw), np.cos(yaw)])  # 선 법선, 칸 쪽으로 맞춤
        n = n if n @ (np.array(ent[:2]) - odom[:2]) > 0 else -n
        self.keep = self.keep or LaneKeep(self.cruise, 0.0)
        self.keep.line = (yaw, n, float(n @ np.array(ent[:2])) - self.offset)

    def keep_step(self, odom):
        """Return (v, w) along the entrance line, or None past the search end."""
        end = self.to_odom(self.line[1])
        if (np.array(odom[:2]) - end[:2]) @ (np.cos(end[2]), np.sin(end[2])) >= 0:
            return None  # 줄 끝 (지도 끝을 지남)
        return self.cruise, self.keep.turn(odom)
