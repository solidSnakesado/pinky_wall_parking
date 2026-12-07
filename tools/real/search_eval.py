#!/usr/bin/env python3
"""tools/real/search_eval.py - 저장된 실물 bag 으로 칸 찾기 두 방식 (표준 / 잰 값만) 을 같은 입력으로 비교 (매번 같은 결과)

역할: bag 마다 탐색 구간 (원래 CRUISE ~ 원래 STOP/FAIL) 의 라이다·카메라를 탐색 노드 (slot_search_node) 와 같은 계산으로
      순서대로 처리해, 칸 크기 방식 standard (표준 230 x 120 기준) 와 measured (size_free, 잰 값 + 본 나눔 선 기억) 가
      칸을 확정하는지, 어디서 (출발 뒤 몇 s, 로봇 몇 mm), 어떤 칸 (출발 기준 중심, 길이, 폭, 변 출처) 인지 표로 낸다.
방법: 실시간 재생 (replay_search.sh) 은 영상을 받는 때가 매번 달라 결과가 흔들림 -> bag 메시지를 시각 순서대로 직접 넣음.
      노드와 같은 것: 출발 = CRUISE 때 odom, 스캔 -> LidarView (라이다 장착 = tf_static + laser_yaw 보정),
      스캔 3 장 뒤부터 영상 0.2 s 마다 -> LineMap.add (이웃 원통 상자 + 물체 가림) -> lines -> fuse (occ, measured 는 mem)
      -> slot_side 1 후보 중 첫째가 cam+lidar 면 최근 6 개, 평균에서 5 mm 안이면 확정. 줄 끝 (row_end) / max_dist 1.0 m 면 FAIL.
      로봇 움직임은 bag 그대로 (원래 주행) 이므로 원래 멈춘 때 + 0.5 s 까지만 봄. 그때까지 확정 못 하면 NONE.
      ROS 노드 없이 패키지 코드만 import. bag 읽기는 bag_video.py
출력: 화면 표 + bag 폴더 옆 search_eval_<시각>.csv
실행: cd ~/pinky_wall_parking && source install/setup.bash &&
      PYTHONNOUSERSITE=1 python3 tools/real/search_eval.py ~/bags/20261207_1445_AC_B_r_1 ~/bags/20261207_1624_AC_B_r_2
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import argparse                                                                     # 인자
import csv                                                                          # 결과 표
import math                                                                         # 각도
import os                                                                           # 경로
import sys                                                                          # bag_video 경로
import time                                                                         # 파일 이름

# --- 외부 라이브러리 ---------------------------------------------------------------
import cv2                                                                          # 영상 풀기
import numpy as np                                                                  # 배열

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bag_video as bv                                                              # noqa: E402  bag 읽기
from pinky_wall_parking_maneuver.obstacles import body_half                         # noqa: E402  차체 치수
from pinky_wall_parking_maneuver.obstacles import ObsParams                         # noqa: E402
from pinky_wall_parking_maneuver.occupancy import LidarView                         # noqa: E402
from pinky_wall_parking_maneuver.row_end import row_end                             # noqa: E402
from pinky_wall_parking_maneuver.slot_fusion import DividerMemory                   # noqa: E402
from pinky_wall_parking_maneuver.slot_fusion import FusionParams                    # noqa: E402
from pinky_wall_parking_maneuver.slot_fusion import fuse                            # noqa: E402
from pinky_wall_parking_vision.line_map import LineMap                              # noqa: E402

CONFIRM_K, CONFIRM_TOL, PERIOD, MIN_SCANS, MAX_DIST = 6, 0.005, 0.2, 3, 1.0          # 노드 기본값 (실물 launch)


def compose(a, b):
    """Return pose a o b (ros_helpers.compose, here without ROS)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]


def relative(a, b):
    """Return pose b seen from pose a (ros_helpers.relative)."""
    dx, dy, c, s = b[0] - a[0], b[1] - a[1], math.cos(a[2]), math.sin(a[2])
    return (c * dx + s * dy, -s * dx + c * dy, b[2] - a[2])


def run(ev, tfs, cam, free, laser_yaw):
    """Return a result dict of one search over the bag (see the module docstring)."""
    od = np.array(ev["odom"])
    od[:, 3] = np.unwrap(od[:, 3])
    cruise = next(t for t, s in ev["search"] if s == "CRUISE")
    stop = next((t for t, s in ev["search"] if t > cruise and s in ("STOP", "FAIL")), od[-1, 0])

    def pose(t):
        return tuple(float(np.interp(t, od[:, 0], od[:, i])) for i in (1, 2, 3))
    start, op = pose(cruise), ObsParams()
    fp = FusionParams(size_free=free)
    view, lmap, mem = LidarView(op), LineMap.with_camera(cam, CONFIRM_TOL), DividerMemory(fp) if free else None
    mounts, scans, img_t, hits = {}, 0, -1e9, []
    events = sorted([(t, 0, s) for t, s in ev["scan"]] + [(t, 1, d) for t, d in ev["img"]], key=lambda q: q[:2])
    out = {"result": "NONE", "orig_stop_s": round(stop - cruise, 1)}
    for t, kind, data in events:
        if t < cruise:
            continue
        if t > stop + 0.5:
            break
        if kind == 0:
            st, fr, a0, da, rmin, rmax, r = data
            if fr not in mounts:
                m = bv.mount(tfs, fr)
                mounts[fr] = (m[0], m[1], m[2] + math.radians(laser_yaw))
            sensor = compose(relative(start, pose(st)), mounts[fr])
            ang = sensor[2] + a0 + da * np.arange(len(r))
            ok = np.isfinite(r) & (r >= rmin) & (r <= rmax)
            view.update(np.column_stack([sensor[0] + r[ok] * np.cos(ang[ok]), sensor[1] + r[ok] * np.sin(ang[ok])]),
                        sensor[:2])
            scans += 1
            continue
        if scans < MIN_SCANS or t - img_t < PERIOD:
            continue
        img_t = t
        st, jpg = bv.dec_image(data)
        bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        odom = relative(start, pose(st))
        (hl, hw, _), cars = body_half(op), view.pucks()
        lmap.add(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), odom,
                 [(*relative(odom, (*c, 0.0))[:2], 0.0, hl, hw) for c in cars] + view.occluders(odom))
        lines = lmap.lines()
        if mem is not None:
            mem.update(lines, odom)
        cands = [c for c in fuse(lines, cars, odom, fp, occ=view.occupied(), mem=mem) if c.side == 1]
        best = cands[0] if cands else None
        if best is not None and best.src["check"] == "cam+lidar":
            hits = (hits + [best])[-CONFIRM_K:]
            mx, my = np.mean([h.cx for h in hits]), np.mean([h.cy for h in hits])
            if len(hits) >= CONFIRM_K and max(math.hypot(h.cx - mx, h.cy - my) for h in hits) <= CONFIRM_TOL:
                return {**out, "result": "DONE", "t_s": round(t - cruise, 1), "robot_x_mm": round(odom[0] * 1000),
                        "slot_x_mm": round(mx * 1000), "slot_y_mm": round(my * 1000),
                        "length_mm": round(np.mean([h.length for h in hits]) * 1000),
                        "width_mm": round(np.mean([h.width for h in hits]) * 1000),
                        "src": f"near {best.src['near']} far {best.src['far']} curb {best.src['curb']}"}
        end = row_end(lines, odom, fp, lmap)
        if end or math.hypot(odom[0], odom[1]) > MAX_DIST:
            return {**out, "result": "FAIL", "t_s": round(t - cruise, 1), "robot_x_mm": round(odom[0] * 1000),
                    "src": "row end" if end else "max_dist"}
    return {**out, "hits": len(hits)}


def main():
    ap = argparse.ArgumentParser(description="bag 으로 칸 찾기 표준 / 잰 값만 비교 (순서대로 처리)")
    ap.add_argument("bags", nargs="+")
    ap.add_argument("--laser-yaw", type=float, default=-2.2, help="라이다 장착 yaw 보정 deg (launch 로그 값)")
    ap.add_argument("--camera", default=None, help="카메라 파일 (기본 vision config/camera_pinky1.yaml)")
    a = ap.parse_args()
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cam = a.camera or os.path.join(repo, "src/pinky_wall_parking_vision/config/camera_pinky1.yaml")
    keys = ["bag", "mode", "result", "t_s", "robot_x_mm", "slot_x_mm", "slot_y_mm", "length_mm", "width_mm", "src",
            "orig_stop_s", "hits"]
    rows = []
    for b in a.bags:
        b = os.path.expanduser(b).rstrip("/")
        print(f"[eval] 읽는 중: {b}", flush=True)
        ev, tfs = bv.load(b)
        if not any(s == "CRUISE" for _, s in ev["search"]):
            print("[eval]   탐색 시작 (CRUISE) 없음: 건너뜀", flush=True)
            continue
        for mode in ("standard", "measured"):
            r = {"bag": os.path.basename(b), "mode": mode, **run(ev, tfs, cam, mode == "measured", a.laser_yaw)}
            rows.append(r)
            print("[eval]   " + " ".join(f"{k} {r[k]}" for k in keys[1:] if k in r), flush=True)
    out = os.path.join(os.path.dirname(os.path.expanduser(a.bags[0]).rstrip("/")),
                       time.strftime("search_eval_%Y%m%d_%H%M.csv"))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in keys} for r in rows)
    print(f"[eval] 저장: {out}")


if __name__ == "__main__":
    main()
