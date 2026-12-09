"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/slot_fusion.py

카메라 칸 선 + 라이다 앞뒤 차 -> 평행 주차 칸 하나

역할: 바닥 지도의 선 (line_map.lines, 지도 좌표) 과 라이다로 찾은 이웃 차 중심으로 빈 칸 사각형을 정한다. ROS 미사용.
방법: docs/slot_fusion.md 참고.
실행: 라이브러리 (runs/fusion_eval.py, 주차 노드 탐색 모드에서 호출 예정)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math  # 각도

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 벡터

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.divider_memory import merge_close  # 가까운 값 묶기
from pinky_wall_parking_maneuver.fusion_params import (
    FusedSlot,  # 결과 칸
    FusionParams,  # 설정값
    why,
)
from pinky_wall_parking_maneuver.lane_frame import (
    classify,  # 나란한 선 / 수직인 선
    frame,  # 차선 쪽 선 좌표
)


def fuse(lines, cars, robot, fp=None, diag=None, occ=None, mem=None, sure=None):
    """Return FusedSlot candidates (best first) from map lines, neighbor car centers and
    robot pose (x, y, yaw).

    If diag (dict) is given, it is filled with the reason for the result (see the module
    docstring).
    occ: points (Nx2, map) where the lidar saw something; None = old rule (camera slot
         must agree with the car gap).
    mem: DividerMemory (size_free only): also use dividers and curb width seen in
         earlier images.
    sure: map lines seen within the camera's sure range; if given, dividers are taken
          from these only.
    """
    fp = fp or FusionParams()
    fr = frame(lines, robot, fp)
    if fr is None:
        lim = math.cos(math.radians(fp.lane_deg))
        along = [
            s1 - s0 for th, d, s0, s1 in lines if abs(math.cos(th - robot[2])) >= lim
        ]
        why(
            diag,
            'no lane line',
            along=len(along),
            longest=round(max(along, default=0.0), 3),
        )
        return []
    e, n, t0, lane = fr
    par, per = classify(lines, e, n, t0, fp)
    if sure is not None:
        # 앞뒤 경계 = 믿을 거리 안에서 본 나눔 선만
        per = classify(sure, e, n, t0, fp)[1]
    rel = math.remainder(math.atan2(e[1], e[0]) - robot[2], 2 * math.pi)  # 선 - 로봇
    info = {
        'lane_len': round(lane[1] - lane[0], 3),  # 진단: 고른 차선 쪽 선
        'lane_deg': round(math.degrees(rel), 1),
        'lane_p': [
            tuple(round(float(v) * 1000) for v in e * s + n * t0) for s in lane
        ],  # 양 끝점 (mm)
        'car_t': [round(float(np.array(c) @ n - t0) * 1000) for c in cars],
    }  # 이웃 차 띠 안 위치 (mm)
    if fp.size_free:  # 잰 연석 선만 (가장 가까운 것)
        curb = [t for t in par if fp.wid_min <= t <= fp.wid_max]
        if curb:
            width, curb_src = min(curb), 'cam'
        elif mem is not None and mem.width() is not None:  # 전에 잰 폭
            width, curb_src = mem.width(), 'cam'
        else:
            why(diag, 'no curb line', par=len(par), **info)
            return []
    else:
        curb = [t for t in par if abs(t - fp.width) < fp.tol_w]
        width, curb_src = (
            (min(curb, key=lambda t: abs(t - fp.width)), 'cam')
            if curb
            else (fp.width, 'std')
        )
    # 칸 띠에 걸친 나눔 선
    divs = sorted(s for s, ta, tb in per if tb > 0.0 and ta < width)
    if fp.size_free and mem is not None:  # + 지도에서 사라진 본 나눔 선
        divs = merge_close(divs + mem.divs(e), fp.div_merge)
    car_s = sorted(
        float(np.array(c) @ e) for c in cars if 0.0 < np.array(c) @ n - t0 < width
    )
    cands = []  # (s0, s1, 앞 출처, 뒤 출처)
    for a, b in zip(divs, divs[1:], strict=False):
        if fp.size_free:  # 간격 = 칸 k 개 (k 가 하나로 정해질 때)
            ks = [k for k in range(1, 6) if fp.len_min <= (b - a) / k <= fp.len_max]
            if len(ks) == 1:
                step, k = (b - a) / ks[0], ks[0]
                cands += [
                    (
                        a + i * step,
                        a + (i + 1) * step,
                        'cam' if i == 0 else 'pitch',
                        'cam' if i == k - 1 else 'pitch',
                    )
                    for i in range(k)
                ]
        elif abs(b - a - fp.length) < fp.tol_l:
            cands.append((a, b, 'cam', 'cam'))
    for s in [] if fp.size_free else divs:
        cands += [(s - fp.length, s, 'std', 'cam'), (s, s + fp.length, 'cam', 'std')]
    for a, b in [] if fp.size_free else zip(car_s, car_s[1:], strict=False):
        lo, hi = a + fp.car_hl, b - fp.car_hl  # 차체 끝 사이 빈 공간
        if hi - lo >= fp.length:
            mid = (lo + hi) / 2
            cands.append((mid - fp.length / 2, mid + fp.length / 2, 'lidar', 'lidar'))
    if not cands:
        why(diag, 'no raw cands', divs=len(divs), cars=len(car_s), **info)
        return []
    in_lane = [
        q for q in cands if lane[0] - fp.tol_l <= q[0] and q[1] <= lane[1] + fp.tol_l
    ]
    ok = [
        q
        for q in in_lane
        if not any(
            q[0] - fp.car_hl + fp.overlap < c < q[1] + fp.car_hl - fp.overlap
            for c in car_s
        )
    ]
    free = ok
    if occ is not None and len(occ):  # 칸 안쪽에 라이다 점 = 찬 칸
        m, os_, ot = fp.occ_margin, np.asarray(occ) @ e, np.asarray(occ) @ n - t0
        band = os_[(ot > m) & (ot < width - m)]
        free = [q for q in ok if not np.any((band > q[0] + m) & (band < q[1] - m))]
    if not free:
        reason = 'occupied' if ok else 'car overlap' if in_lane else 'outside lane'
        why(diag, reason, raw=len(cands), in_lane=len(in_lane), **info)
        return []
    ok = free
    cam = sorted(
        (q for q in ok if q[2] != 'lidar'),
        key=lambda q: -((q[2] == 'cam') + (q[3] == 'cam')),
    )  # pitch = 0
    picked, used = [], set()  # (후보, check)
    if occ is not None:  # 카메라 = 위치, 라이다 = 빈 칸 확인
        gaps = [
            q
            for q in ok
            if q[2] == 'lidar'
            and all(abs(sum(c[:2]) - sum(q[:2])) >= fp.length for c in cam)
        ]
        picked = [(c, 'cam+lidar') for c in cam] + [(q, 'lidar only') for q in gaps]
        ok = []
        used = set(range(len(cam)))
    for q in (q for q in ok if q[2] == 'lidar'):
        mid = (q[0] + q[1]) / 2
        same = [
            k for k, c in enumerate(cam) if abs((c[0] + c[1]) / 2 - mid) < fp.length / 2
        ]
        used.update(same)
        agree = [
            cam[k] for k in same if abs((cam[k][0] + cam[k][1]) / 2 - mid) <= fp.agree
        ]
        picked.append(
            (agree[0], 'cam+lidar')
            if agree
            else (q, 'lidar(cam mismatch)' if same else 'lidar only')
        )
    picked += [(c, 'cam only') for k, c in enumerate(cam) if k not in used]
    rank = {'cam+lidar': 3, 'cam only': 2, 'lidar(cam mismatch)': 1, 'lidar only': 1}
    s_robot = float(np.array(robot[:2]) @ e)
    picked.sort(
        key=lambda p: (
            rank[p[1]],
            (p[0][2] == 'cam') + (p[0][3] == 'cam'),
            -abs((p[0][0] + p[0][1]) / 2 - s_robot),
        ),
        reverse=True,
    )
    side = 1 if e[0] * n[1] - e[1] * n[0] < 0 else -1  # n 이 e 오른쪽이면 +1
    best = []  # 같은 칸은 가장 좋은 것만
    for (s0, s1, near, far), check in picked:
        q = e * (s0 + s1) / 2 + n * (t0 + width / 2)
        f = FusedSlot(
            float(q[0]),
            float(q[1]),
            math.atan2(e[1], e[0]),
            s1 - s0,
            width,
            side,
            {'lane': 'cam', 'curb': curb_src, 'near': near, 'far': far, 'check': check},
        )
        if all(math.hypot(f.cx - g.cx, f.cy - g.cy) > fp.tol_l for g in best):
            best.append(f)
    why(diag, 'ok', cands=len(best))
    return best
