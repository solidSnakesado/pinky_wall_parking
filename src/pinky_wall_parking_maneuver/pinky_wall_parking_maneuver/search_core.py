"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/search_core.py - 칸 탐색 계산 한 곳 (ROS 없이, 노드와 bag 도구 공용)

역할: 탐색 한 번 (출발 ~ 확정 / 실패) 의 계산과 상태. 탐색 노드 (slot_search_node) 와 bag 재생 도구 (tools/real/search_eval.py)
      가 같은 클래스를 써서 계산이 한 곳에만 있다. 자세는 모두 출발 기준 (출발 = 원점, 진행 = +x).
방법: scan  : 스캔 점 -> LidarView (원통 = 이웃 차 중심, 모든 점 격자 = 물체가 있는 곳, 모양 무관) + 충돌 방지 (search_guard)
              + 옆에 주차된 물체 비켜 가기 (lane_avoid -> LaneKeep.limit. 옆 물체로는 닿기 직전에만 멈춤)
      image : LineMap.add (영상, 자세, 이웃 차 상자 + 라이다가 본 물체 자리 가림) -> 지도 선 -> LaneRef (차선보다 로봇 쪽
              조각 = 바닥 반사 뺌, 기준 확인) -> 차선을 못 본 채 lane_lost 넘게 가면 end -> LaneKeep (선 기준 주행, 선 전에는
              라이다 이웃 줄) -> DividerMemory (size_free) -> fuse -> check -> 줄 끝 (차선 기준이 정해진 뒤, row_end_frames 장 연속이면 end)
              fuse 의 나눔 선 = 카메라가 믿을 거리 안에서 본 선 (LineMap.lines(sure=True)): 먼 선만 보고는 칸을 정하지 않고 더 다가감
      check : slot_side 쪽 후보만. 첫 후보 (pick n >= 1 이면 진행 방향 n 번째 빈 칸) 가 need 출처이고 최근 confirm_k 개가
              모두 평균에서 confirm_tol 안이면 확정 (image 가 True)
      goal  : 확정한 confirm_k 개의 평균 칸 (중심, 방향, 길이, 폭) + 이웃 차 + 칸 둘레 물체 격자
      log 는 그 장에서 남길 로그 문장 (노드가 출력), last 는 기록용 판단 근거 (search_record)
실행: 라이브러리.
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math                                                                         # 거리, 각도

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np                                                                  # 평균
from pinky_wall_parking_vision.line_map import LineMap                              # 칸 선 지도

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.divider_memory import DividerMemory                # 본 나눔 선 기억 (size_free)
from pinky_wall_parking_maneuver.lane_avoid import side_limit                       # 옆에 주차된 물체 비켜 가기
from pinky_wall_parking_maneuver.lane_keep import LaneKeep                          # 선 기준 주행
from pinky_wall_parking_maneuver.lane_ref import LaneRef                            # 처음 차선 쪽 선 기준
from pinky_wall_parking_maneuver.obstacles import body_half                         # 차체 치수
from pinky_wall_parking_maneuver.occupancy import LidarView                         # 원통 + 물체 있는 곳 누적
from pinky_wall_parking_maneuver.pose_math import relative                          # 로봇 기준 자세
from pinky_wall_parking_maneuver.row_end import row_end                             # 줄 끝 판정
from pinky_wall_parking_maneuver.row_end import Streak                              # 연속 장 수
from pinky_wall_parking_maneuver.search_guard import guard_hit                      # 탐색 중 부딪힘 막기
from pinky_wall_parking_maneuver.slot_fusion import fuse                            # 칸 융합
from pinky_wall_parking_maneuver.slot_fusion import pick_along                      # n 번째 빈 칸

DEFAULTS = {"cruise_v": 0.03, "k_yaw": 1.5, "need": "cam+lidar", "confirm_k": 6, "confirm_tol": 0.005,
            "slot_side": 1, "pick": 0, "row_end_frames": 3, "approach_deg": 10.0, "approach_max": 0.15,
            "guard_gap": 0.03, "lane_lost": 0.30, "camera_file": ""}                # 탐색 판단 파라미터 기본값


def skip_text(best, n_cands, diag, n_lines, cars):
    """Return the search log text when no candidate can be used for confirmation (slot_search_node)."""
    what = (f"best ({best.cx:.3f}, {best.cy:.3f}) {best.src['check']}, {n_cands} cands" if best
            else "no candidate (" + " ".join(f"{k} {v}" for k, v in diag.items()) + ")")
    pucks = ", ".join(f"({c[0]:.3f}, {c[1]:.3f})" for c in cars)
    return f"skip: {what} | lines {n_lines} | cars [{pucks}]"


class SearchCore:
    """One search run: p = parameters (DEFAULTS keys), fp = FusionParams, op = ObsParams."""

    def __init__(self, p, fp, op):
        self.p, self.fp, self.op = p, fp, op
        self.track, self.hits, self.scans, self.end, self.last = LidarView(op), [], 0, None, {}
        self.map = LineMap.with_camera(p["camera_file"], p["confirm_tol"])          # 한 줄·잰 오차 <= confirm_tol 기준
        self.keep = LaneKeep(p["cruise_v"], p["k_yaw"], fp, side=p["slot_side"],
                             approach_deg=p["approach_deg"],                        # 선 기준 주행 (새 선, 선 전 칸 쪽으로)
                             approach_max=p["approach_max"])
        self.mem = DividerMemory(fp) if fp.size_free else None                      # 본 나눔 선·폭 (새 탐색)
        self.lane = LaneRef(fp)                                                     # 차선 기준 (새 탐색)
        self.streak = Streak(p["row_end_frames"])                                   # 줄 끝 연속 장 수 (새 탐색)
        self.dbg_t, self.log = -1e9, []                                             # 진단 로그 시각, 이 장의 로그
        self.raw, self.lines, self.boxes, self.occ, self.cands = [], [], [], [], []  # 이 장의 중간 결과 (그림·기록용)

    def scan(self, pts, robot, sensor_xy):
        """Add scan points pts (lidar at sensor_xy, robot pose robot); return the guard text if too close, else None."""
        self.track.update(pts, sensor_xy)
        self.scans += 1
        line = self.keep.line or self.keep.row                                      # 주행 기준 선 (없으면 피하기 없음)
        self.keep.limit = line and side_limit(self.track.occupied(), robot, line, self.op, self.op.margin
                                              + self.track.cell, self.keep.max_a, self.keep.cp.turn_radius)
        if self.p["guard_gap"] > 0:                                                 # 옆은 닿기 직전 (계획 여유) 만, 앞은 guard_gap
            return guard_hit(pts, robot, self.op, self.p["slot_side"], self.p["guard_gap"], side_gap=self.op.margin)
        return None

    def image(self, rgb, odom, now):
        """Process one image taken at robot pose odom (time now, s); return True when the slot is confirmed."""
        self.log = []
        (hl, hw, _), cars = body_half(self.op), self.track.pucks()                  # 차체 반치수, 이웃 차 중심 (출발 기준)
        boxes = [(*relative(odom, (*c, 0.0))[:2], 0.0, hl, hw) for c in cars]       # 로봇 기준 상자 (방향 = 진행 방향)
        self.boxes = boxes + self.track.occluders(odom)                             # + 라이다가 본 물체와 그 뒤 (가림)
        self.map.add(rgb, odom, self.boxes)
        self.occ, self.raw = self.track.occupied(), self.map.lines()                # 라이다가 본 물체 점 (모양 무관)
        self.lines = lines = self.lane.clean(self.raw, odom, self.occ)              # 차선보다 로봇 쪽 조각 뺌
        diag = {}
        if self.keep.limit is not None and self.lane.ref is not None:               # 물체를 비켜 가는 동안은
            self.lane.seen_s = float(self.lane.ref[0] @ np.asarray(odom[:2]))       # 차선 못 본 거리를 세지 않음
        if self.lane.note:                                                          # 기준 버림 / 옮김
            self.log.append(self.lane.note)
        if self.p["lane_lost"] > 0 and self.lane.unseen(odom) > self.p["lane_lost"]:
            self.end = f"lane lost: lane line not seen for {self.lane.unseen(odom):.3f} m"
            return False
        if self.keep.line is None:                                                  # 선 전: 라이다 이웃 줄 (영상마다 갱신)
            first = self.keep.row is None
            if self.keep.set_row(cars) and first:
                self.log.append(f"approach: neighbor row {math.degrees(self.keep.row[0]):+.1f} deg, "
                                f"target t {self.keep.row[2] * 1000:.0f} mm")
        if self.keep.update(lines, odom):                                           # 처음 고른 차선 쪽 선
            self.log.append(self.keep.text(odom))
        if self.mem is not None:
            self.mem.update(lines, odom)
        done = self.check(fuse(lines, cars, odom, self.fp, diag=diag, occ=self.occ, mem=self.mem,
                               sure=self.map.lines(sure=True)), len(lines), cars, diag, now)
        ref = getattr(lines, "lane_ref", None) is not None                          # 차선 기준이 정해진 뒤에만 줄 끝
        self.end = self.streak.update(row_end(lines, odom, self.fp, self.map) if ref else None)
        return done

    def check(self, cands, n_lines, cars, diag, now):
        """Update the confirmation run with this image's candidates; return True when confirmed."""
        diag["wrong_side"] = sum(c.side != self.p["slot_side"] for c in cands)     # 반대편 (차로 쪽) 후보 수
        self.cands = cands = [c for c in cands if c.side == self.p["slot_side"]]    # 반대편 칸은 확정에 안 씀
        best = cands[0] if cands else None
        if self.p["pick"] > 0:                                                      # 진행 방향으로 n 번째 빈 칸
            best = pick_along(cands, self.p["pick"], self.p["need"])
        self.last = {"cands": cands, "wrong_side": diag["wrong_side"], "best": best, "diag": dict(diag),
                     "hits": len(self.hits), "spread": None}                       # 기록용 (확정에 못 쓰는 경우)
        if best is None or best.src["check"] != self.p["need"]:
            if now - self.dbg_t >= 1.0:                                             # 진단: 확정에 못 쓰는 경우 (1 초 1 번)
                self.dbg_t = now
                self.log.append(skip_text(best, len(cands), diag, n_lines, cars))
            return False
        self.hits = (self.hits + [best])[-self.p["confirm_k"]:]                     # 최근 confirm_k 개
        mx, my = np.mean([h.cx for h in self.hits]), np.mean([h.cy for h in self.hits])
        spread = max(math.hypot(h.cx - mx, h.cy - my) for h in self.hits)           # 평균에서 가장 먼 후보
        self.last.update(hits=len(self.hits), spread=spread)
        self.log.append(f"candidate ({best.cx:.3f}, {best.cy:.3f}) {best.src} "
                        f"[{len(self.hits)}, spread {spread * 1000:.1f} mm]")
        return len(self.hits) >= self.p["confirm_k"] and spread <= self.p["confirm_tol"]

    def goal(self):
        """Return the confirmed slot: pose (cx, cy, yaw), size (length, width), neighbor cars, object cells near it."""
        h = self.hits
        cx, cy = float(np.mean([s.cx for s in h])), float(np.mean([s.cy for s in h]))
        yaw = math.atan2(np.mean([math.sin(s.yaw) for s in h]), np.mean([math.cos(s.yaw) for s in h]))
        size = (float(np.mean([s.length for s in h])), float(np.mean([s.width for s in h])))
        near = 2.0 * size[0] + 0.05                                                 # 칸 둘레 (앞뒤 이웃 칸 + 여유)
        occ = [(float(x), float(y)) for x, y in self.track.occupied() if math.hypot(x - cx, y - cy) <= near]
        return (cx, cy, yaw), size, self.track.pucks(), occ                         # 모양 무관 물체 격자
