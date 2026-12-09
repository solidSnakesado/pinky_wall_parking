"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_drive.py - 주차장 주행 순서 (상태 기계) 계산

역할: 입구에서 출발해 주차까지 무엇을 언제 할지 정한다 (lot_drive_node 가 ROS 입출력). ROS 미사용.
      상태 이름·전이는 board/lot_v23_diagrams/lot_drive_fsm.yaml 표와 같음. 지금 (1 단계) 은 평행 주차 길만:
      IDLE -> ENTER (입구 차로에서 평행 주차 차로로 차선 바꿈, 지도 길) -> PAR_SEARCH (slot_search 가 칸 찾기)
      -> PAR_PARK (slot_parallel 이 주차) -> PARKED. 칸이 다 차면 (줄 끝) PAR_FULL 에서 멈춤 (U 턴은 2 단계).
      어디서든 자식 노드 실패 = FAIL
- 차선 바꿈: 지도 (lot_map) 의 평행 줄 탐색 시작 자세로 가는 Reeds-Shepp 경로 (car_path.plan, 회전 반경 = 주차와 같음).
  탐색 시작 = 첫 나눔 선 lead 앞. lead 는 lead_max (시뮬에서 검증된 탐색 출발 거리) 부터 줄여 가며 전진만으로 갈 수 있는
  가장 큰 값 (입구가 줄에 가까워 차선 바꿀 거리가 모자라면 줄임). 줄일 간격 = 경로 점 간격 (CarParams.step)
- 자세: 지도 좌표 = 출발 자세 (지도 start) 에서 odom 변화만큼 (odom 원점이 어디든 됨, 실물 누적 odom 도)
- 판단 기록 (학습 데이터): 판단·상태가 바뀔 때마다 dict (record) -> 노드가 lot_drive/debug 에 JSON 으로 발행, bag 녹화.
  내용: t, event, state, park_type, pose (지도 좌표), decision (name, options, choice, rule) 또는 이유
실행: 라이브러리 (lot_drive_node, test_lot_drive)
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np                                                                  # lead 후보

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.car_path import CarParams                          # 회전 반경, 점 간격
from pinky_wall_parking_maneuver.car_path import PathFollower                       # 경로 추종
from pinky_wall_parking_maneuver.car_path import plan                               # Reeds-Shepp 경로
from pinky_wall_parking_maneuver.lane_keep import LaneKeep                          # 탐색 목표 옆 거리
from pinky_wall_parking_maneuver.lot_map import search_start                        # 탐색 시작 자세
from pinky_wall_parking_maneuver.lot_map import stations                            # 나눔 선 위치
from pinky_wall_parking_maneuver.lot_map import travel                              # 진행 방향
from pinky_wall_parking_maneuver.pose_math import compose                           # 자세 곱
from pinky_wall_parking_maneuver.pose_math import relative                          # 상대 자세

PARK_TYPES = ("parallel",)                                                          # 1 단계 (front, rear 는 3 단계)
END_REASONS = ("row end", "max_dist")                                               # 탐색 FAIL 중 "칸 없음" (row_end, 노드 글)


def rnd(v, k=4):
    return round(float(v), k)


class LotDrive:
    """Parking-lot drive sequence. lot = lot_map.Lot, park_type, lead_max (m), cp = CarParams."""

    def __init__(self, lot, park_type, lead_max, cp=None):
        if park_type not in PARK_TYPES:
            raise ValueError(f"park_type must be one of {PARK_TYPES}: {park_type}")
        self.lot, self.park_type, self.lead_max = lot, park_type, lead_max
        self.cp     = cp or CarParams()
        self.offset = LaneKeep(0.0, 0.0).offset                                     # 탐색이 맞추는 선 옆 거리 (같은 값)
        self.state, self.odom0, self.follow = "IDLE", None, None
        self.t, self.pose, self.records, self.calls = 0.0, None, [], []             # 기록·서비스 호출 (노드가 꺼냄)

    # --- 좌표 ---------------------------------------------------------------------
    def to_map(self, odom):
        """Map pose of the robot: map start composed with the odom change since begin()."""
        return compose(self.lot.start, relative(self.odom0, odom))

    def to_odom(self, pose):
        """Odom pose of a map pose."""
        return compose(self.odom0, relative(self.lot.start, pose))

    # --- 기록 ---------------------------------------------------------------------
    def go(self, state, event, **extra):
        self.state = state
        self.record(event, **extra)

    def record(self, event, **extra):
        p = self.pose or self.lot.start
        self.records.append({"t": rnd(self.t, 3), "event": event, "state": self.state, "park_type": self.park_type,
                             "pose": [rnd(p[0]), rnd(p[1]), rnd(p[2])], **extra})

    # --- 차선 바꿈 -----------------------------------------------------------------
    def lane_change(self, row, odom):
        """Return (gears, lead, goal map pose): the largest lead <= lead_max reachable driving forward only."""
        pose = self.to_map(odom)
        u = travel(row, pose[2])
        ahead = stations(row, u)[0] - float(u @ (np.array(pose[:2]) - row.lane[0]))  # 첫 나눔 선까지 (차선 방향 m)
        for lead in np.arange(min(self.lead_max, ahead), 0.0, -self.cp.step):
            goal = search_start(row, pose[2], self.offset, lead)
            gears = plan(odom, self.to_odom(goal), self.cp, final_dir=1)
            if gears and all(d == 1 for _, d in gears):                             # 후진 없이 (차로 주행)
                return gears, float(lead), goal
        return None, 0.0, None

    # --- 입력 ---------------------------------------------------------------------
    def begin(self, odom, t):
        """Start at the map start pose (robot placed at the lot entrance). Return False unless IDLE (once per run)."""
        if self.state != "IDLE":                                                    # 다시 시작 = 노드 재시작 (출발 자리)
            return False
        self.t, self.odom0 = t, odom
        self.pose = self.to_map(odom)
        row = self.lot.rows["PAR"]
        self.record("start", decision={"name": "row", "options": sorted(self.lot.rows), "choice": "PAR",
                                       "rule": f"park_type {self.park_type}"})
        gears, lead, goal = self.lane_change(row, odom)
        if gears is None:
            self.go("FAIL", "fail", reason="lane change: no forward path to the parallel lane")
            return True
        self.follow = PathFollower(gears, self.cp)
        self.go("ENTER", "enter", lead=rnd(lead), goal=[rnd(v) for v in goal],
                gears=len(gears), length=rnd(sum(np.hypot(*np.diff(g[:, :2], axis=0).T).sum() for g, _ in gears)))
        return True

    def step(self, odom, t):
        """Return (v, w) for this control tick, or None when another node drives (or stopped)."""
        self.t, self.pose = t, self.to_map(odom) if self.odom0 is not None else None
        if self.state != "ENTER":
            return None
        v, w = self.follow.step(odom)
        if self.follow.done:
            self.calls.append("slot_search/start")                                  # 노드가 서비스 호출
            self.go("PAR_SEARCH", "search_start")
            return 0.0, 0.0
        return v, w

    def on_search(self, rec):
        """slot_search/debug record (dict): DONE -> PAR_PARK, FAIL -> PAR_FULL (no free slot) or FAIL."""
        if self.state != "PAR_SEARCH" or rec.get("event") not in ("DONE", "FAIL"):
            return
        if rec["event"] == "DONE":
            return self.go("PAR_PARK", "slot_found", goal=rec.get("goal"),
                           decision={"name": "park", "options": ["park", "continue"], "choice": "park",
                                     "rule": "slot_search confirmed (pick)"})
        reason = rec.get("end") or ""
        if reason.startswith(END_REASONS):
            return self.go("PAR_FULL", "row_full", reason=reason,
                           decision={"name": "after_row", "options": ["uturn", "stop"], "choice": "stop",
                                     "rule": "stage 1 (uturn = stage 2)"})
        self.go("FAIL", "fail", reason=f"slot_search: {reason}")

    def on_park(self, text):
        """slot_parallel/state text: DONE -> PARKED, FAIL / STOP ... -> FAIL."""
        if self.state != "PAR_PARK":
            return
        if text == "DONE":
            self.go("PARKED", "parked")
        elif text.startswith(("FAIL", "STOP")):
            self.go("FAIL", "fail", reason=f"slot_parallel: {text}")
