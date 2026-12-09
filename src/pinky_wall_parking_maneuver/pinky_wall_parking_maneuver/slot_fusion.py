"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/slot_fusion.py - 카메라 칸 선 + 라이다 앞뒤 차 -> 평행 주차 칸 하나

역할: 바닥 지도의 선 (line_map.lines, 지도 좌표) 과 라이다로 찾은 이웃 차 중심으로 빈 칸 사각형을 정한다. ROS 미사용.
방법: 차선 쪽 선 (로봇에 가장 가까운 나란한 긴 선) 의 방향 e, 칸 쪽 법선 n 으로 s (차선을 따라), t (칸 쪽) 좌표를 둔다.
      - 방향·차선 쪽 경계: 카메라 차선 쪽 선 (없으면 칸 없음)
      - 연석 쪽 경계: 카메라 연석 선 (간격 width +- tol_w), 없으면 표준 폭 width (칸 규격 = 사전 지식)
      - 앞뒤 경계: 1) 나눔 선 두 개 (간격 length +- tol_l)  2) 나눔 선 하나 + 표준 길이 (반대쪽은 차 끝과 겹치지 않아야)
                   3) 라이다 앞뒤 차 사이 빈 공간 (차체 끝 사이 >= length) 가운데 + 표준 길이
        sure (line_map.lines(sure=True) = 카메라가 믿을 거리 안에서 본 선) 를 넘기면 나눔 선은 그 선만 씀:
        멀리서만 본 나눔 선은 위치가 어긋나 (12-09 실물 8-13 mm) 칸 앞뒤 경계로 쓰지 않음. 차선·연석 선은 lines 그대로
      - 칸 띠 (0 < t < 폭) 안의 차 중심이 칸 안에 있으면 "차 있음" -> 빼고, 차체가 칸 안으로 overlap 넘게 들어와도 뺌
      - 칸은 카메라 차선 쪽 선이 보인 구간 (+- tol_l) 안에만 둠 (선 밖의 빈 곳을 칸으로 잡지 않게)
      - 차선 쪽 선은 로봇 진행 방향과 lane_deg 안으로 나란한 선만 (나눔 선 옆을 지날 때 나눔 선을 고르지 않게),
        그중 로봇에서 선분까지 가장 가까운 선 (무한 직선 거리로 고르면 기울어진 가짜 선이 늘린 쪽으로 가까워 보임)
        고른 선과 lane_merge 안의 나란한 조각은 같은 선으로 묶음 (거리 = 길이 가중 평균, 보인 구간 = 합집합)
      - 카메라 후보와 라이다 빈 공간 후보가 같은 칸이면 중심 차이 agree 안일 때만 카메라 (check cam+lidar),
        다르면 라이다 (lidar(cam mismatch)). 한쪽만 있으면 cam only / lidar only. 임시 규칙: 실제 차는 칸 가운데에
        서 있지 않을 수 있어 라이다만으로는 칸 경계가 틀릴 수 있음 -> 카메라 나눔 선 정확도를 높인 뒤 다시 정함
      - occ (라이다로 물체가 있다고 본 점, 지도 좌표) 를 넘기면: 칸 사각형 안쪽 (선에서 occ_margin 안쪽) 에 그 점이
        있는 후보는 뺌 (모양과 관계없이 찬 칸). 칸 위치는 카메라가 정하고 라이다는 "칸 안에 물체 없음" 만 확인:
        남은 카메라 후보는 모두 cam+lidar, 카메라 후보와 겹치지 않는 라이다 빈 공간 후보는 lidar only
        (이웃이 핑키가 아니어도 되고, 원통 위치 오차가 칸 위치에 들어가지 않음)
      - size_free (표준 크기 없이): 연석 선 (wid_min ~ wid_max 안 가장 가까운 나란한 선) 과 나눔 선 두 개
        (간격 len_min ~ len_max) 를 모두 카메라로 본 칸만 후보. 선 하나 + 표준 길이, 표준 폭, 라이다 빈 공간 칸은 안 씀.
        크기 = 잰 값. 하한·상한은 로봇 크기 (길이 118, 폭 110 mm) 기준 (가짜 칸 거르기)
        DividerMemory (mem) 를 넘기면: 지도에서 사라진 나눔 선 (div_hits 번 이상 본 것) 과 연석 폭 (중간값) 도 씀.
        이웃 나눔 선 간격이 칸 하나 길이 범위를 넘으면 칸 k 개로 나눔 (len_min ~ len_max 에 맞는 k 가 하나일 때만,
        나눈 자리의 변 출처 = pitch). 안 보인 나눔 선 (예: 이웃 물체에 가려짐) 자리를 잰 간격으로 정함
      - 후보 순서: check (cam+lidar > cam only > lidar) -> 카메라로 본 앞뒤 변 수 -> 로봇에서 가까운 것
      차선 쪽 선 고르기 (pick, frame, classify) 는 lane_frame.py, 차선 기준 (LaneRef) 은 lane_ref.py,
      나눔 선 기억 (DividerMemory) 은 divider_memory.py, 설정값과 칸 자료 (FusionParams, FusedSlot, Lines) 는 fusion_params.py
      pick_along: 후보 중 check 가 맞는 것을 차선 방향 순서로 세어 n 번째 (빈 칸이 여럿일 때 칸 고르기)
      결과 FusedSlot: 중심, 방향 (로봇 진행 방향 쪽), 길이, 폭, side (+1 = 칸이 진행 방향 오른쪽), 변별 출처 + check
      diag (dict) 를 넘기면 reason 을 채움: ok / no lane line (나란한 선 수, 가장 긴 길이) / no raw cands (나눔 선 수,
      칸 띠 안 차 수) / outside lane, car overlap, occupied (처음 후보 수, 보인 구간 안 후보 수). 차선 쪽 선을 고른 뒤의 이유에는
      그 선의 보인 길이 lane_len (m), 로봇 진행 방향과의 각도 lane_deg, 양 끝점 lane_p (지도 mm),
      이웃 차마다 칸 띠 안 위치 car_t (mm, 0 ~ 폭 = 띠 안)
실행: 라이브러리 (runs/fusion_eval.py, 주차 노드 탐색 모드에서 호출 예정)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math                                                                         # 각도

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np                                                                  # 벡터

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.divider_memory import merge_close                  # 가까운 값 묶기
from pinky_wall_parking_maneuver.fusion_params import FusedSlot                     # 결과 칸
from pinky_wall_parking_maneuver.fusion_params import FusionParams                  # 설정값
from pinky_wall_parking_maneuver.lane_frame import classify                         # 나란한 선 / 수직인 선
from pinky_wall_parking_maneuver.lane_frame import frame                            # 차선 쪽 선 좌표


def why(diag, reason, **counts):
    """Store the reason (and counts) of the last fuse() result in diag, if given."""
    if diag is not None:
        diag.clear()
        diag.update(reason=reason, **counts)


def fuse(lines, cars, robot, fp=None, diag=None, occ=None, mem=None, sure=None):
    """Return FusedSlot candidates (best first) from map lines, neighbor car centers and robot pose (x, y, yaw).

    If diag (dict) is given, it is filled with the reason for the result (see the module docstring).
    occ: points (Nx2, map) where the lidar saw something; None = old rule (camera slot must agree with the car gap).
    mem: DividerMemory (size_free only): also use dividers and curb width seen in earlier images.
    sure: map lines seen within the camera's sure range; if given, dividers are taken from these only.
    """
    fp = fp or FusionParams()
    fr = frame(lines, robot, fp)
    if fr is None:
        lim = math.cos(math.radians(fp.lane_deg))
        along = [s1 - s0 for th, d, s0, s1 in lines if abs(math.cos(th - robot[2])) >= lim]
        why(diag, "no lane line", along=len(along), longest=round(max(along, default=0.0), 3))
        return []
    e, n, t0, lane = fr
    par, per = classify(lines, e, n, t0, fp)
    if sure is not None:
        per = classify(sure, e, n, t0, fp)[1]                                       # 앞뒤 경계 = 믿을 거리 안에서 본 나눔 선만
    info = {"lane_len": round(lane[1] - lane[0], 3),                                # 진단: 고른 차선 쪽 선
            "lane_deg": round(math.degrees(math.remainder(math.atan2(e[1], e[0]) - robot[2], 2 * math.pi)), 1),
            "lane_p": [tuple(round(float(v) * 1000) for v in e * s + n * t0) for s in lane],  # 양 끝점 (mm)
            "car_t": [round(float(np.array(c) @ n - t0) * 1000) for c in cars]}     # 이웃 차 띠 안 위치 (mm)
    if fp.size_free:                                                                # 잰 연석 선만 (가장 가까운 것)
        curb = [t for t in par if fp.wid_min <= t <= fp.wid_max]
        if curb:
            width, curb_src = min(curb), "cam"
        elif mem is not None and mem.width() is not None:                           # 전에 잰 폭
            width, curb_src = mem.width(), "cam"
        else:
            why(diag, "no curb line", par=len(par), **info)
            return []
    else:
        curb = [t for t in par if abs(t - fp.width) < fp.tol_w]
        width, curb_src = (min(curb, key=lambda t: abs(t - fp.width)), "cam") if curb else (fp.width, "std")
    divs = sorted(s for s, ta, tb in per if tb > 0.0 and ta < width)                # 칸 띠에 걸친 나눔 선
    if fp.size_free and mem is not None:                                            # + 지도에서 사라진 본 나눔 선
        divs = merge_close(divs + mem.divs(e), fp.div_merge)
    car_s = sorted(float(np.array(c) @ e) for c in cars if 0.0 < np.array(c) @ n - t0 < width)
    cands = []                                                                      # (s0, s1, 앞 출처, 뒤 출처)
    for a, b in zip(divs, divs[1:]):
        if fp.size_free:                                                            # 간격 = 칸 k 개 (k 가 하나로 정해질 때)
            ks = [k for k in range(1, 6) if fp.len_min <= (b - a) / k <= fp.len_max]
            if len(ks) == 1:
                step, k = (b - a) / ks[0], ks[0]
                cands += [(a + i * step, a + (i + 1) * step, "cam" if i == 0 else "pitch",
                           "cam" if i == k - 1 else "pitch") for i in range(k)]
        elif abs(b - a - fp.length) < fp.tol_l:
            cands.append((a, b, "cam", "cam"))
    for s in [] if fp.size_free else divs:
        cands += [(s - fp.length, s, "std", "cam"), (s, s + fp.length, "cam", "std")]
    for a, b in [] if fp.size_free else zip(car_s, car_s[1:]):
        lo, hi = a + fp.car_hl, b - fp.car_hl                                       # 차체 끝 사이 빈 공간
        if hi - lo >= fp.length:
            mid = (lo + hi) / 2
            cands.append((mid - fp.length / 2, mid + fp.length / 2, "lidar", "lidar"))
    if not cands:
        why(diag, "no raw cands", divs=len(divs), cars=len(car_s), **info)
        return []
    in_lane = [q for q in cands if lane[0] - fp.tol_l <= q[0] and q[1] <= lane[1] + fp.tol_l]
    ok = [q for q in in_lane
          if not any(q[0] - fp.car_hl + fp.overlap < c < q[1] + fp.car_hl - fp.overlap for c in car_s)]
    free = ok
    if occ is not None and len(occ):                                                # 칸 안쪽에 라이다 점 = 찬 칸
        m, os_, ot = fp.occ_margin, np.asarray(occ) @ e, np.asarray(occ) @ n - t0
        band = os_[(ot > m) & (ot < width - m)]
        free = [q for q in ok if not np.any((band > q[0] + m) & (band < q[1] - m))]
    if not free:
        reason = "occupied" if ok else "car overlap" if in_lane else "outside lane"
        why(diag, reason, raw=len(cands), in_lane=len(in_lane), **info)
        return []
    ok = free
    cam = sorted((q for q in ok if q[2] != "lidar"), key=lambda q: -((q[2] == "cam") + (q[3] == "cam")))  # pitch = 0
    picked, used = [], set()                                                        # (후보, check)
    if occ is not None:                                                             # 카메라 = 위치, 라이다 = 빈 칸 확인
        gaps = [q for q in ok if q[2] == "lidar" and all(abs(sum(c[:2]) - sum(q[:2])) >= fp.length for c in cam)]
        picked, ok = [(c, "cam+lidar") for c in cam] + [(q, "lidar only") for q in gaps], []
        used = set(range(len(cam)))
    for q in (q for q in ok if q[2] == "lidar"):
        mid = (q[0] + q[1]) / 2
        same = [k for k, c in enumerate(cam) if abs((c[0] + c[1]) / 2 - mid) < fp.length / 2]
        used.update(same)
        agree = [cam[k] for k in same if abs((cam[k][0] + cam[k][1]) / 2 - mid) <= fp.agree]
        picked.append((agree[0], "cam+lidar") if agree else (q, "lidar(cam mismatch)" if same else "lidar only"))
    picked += [(c, "cam only") for k, c in enumerate(cam) if k not in used]
    rank = {"cam+lidar": 3, "cam only": 2, "lidar(cam mismatch)": 1, "lidar only": 1}
    s_robot = float(np.array(robot[:2]) @ e)
    picked.sort(key=lambda p: (rank[p[1]], (p[0][2] == "cam") + (p[0][3] == "cam"),
                               -abs((p[0][0] + p[0][1]) / 2 - s_robot)), reverse=True)
    side = 1 if e[0] * n[1] - e[1] * n[0] < 0 else -1                               # n 이 e 오른쪽이면 +1
    best = []                                                                       # 같은 칸은 가장 좋은 것만
    for (s0, s1, near, far), check in picked:
        q = e * (s0 + s1) / 2 + n * (t0 + width / 2)
        f = FusedSlot(float(q[0]), float(q[1]), math.atan2(e[1], e[0]), s1 - s0, width, side,
                      {"lane": "cam", "curb": curb_src, "near": near, "far": far, "check": check})
        if all(math.hypot(f.cx - g.cx, f.cy - g.cy) > fp.tol_l for g in best):
            best.append(f)
    why(diag, "ok", cands=len(best))
    return best


def pick_along(cands, n, need):
    """Return the n-th (1 = first) candidate with check == need along the lane direction, or None."""
    ok = sorted((q for q in cands if q.src["check"] == need),
                key=lambda q: q.cx * math.cos(q.yaw) + q.cy * math.sin(q.yaw))
    return ok[n - 1] if len(ok) >= n else None
