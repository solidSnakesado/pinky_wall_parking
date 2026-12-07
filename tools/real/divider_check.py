#!/usr/bin/env python3
"""tools/real/divider_check.py - bag 으로 탐색 때 카메라 지도에 칸 나눔 선이 언제 잡혔는지 보기 (가림 처리 비교)

역할: 실물 bag 하나의 탐색 구간 (CRUISE ~ STOP/FAIL) 을 탐색 노드와 같은 계산으로 다시 돌려, 칸 나눔 선 (차선과 수직인 선)
      이 카메라 지도에 들어왔는지, 라이다로 본 물체 뒤를 가리는 처리 (occluders) 때문에 빠졌는지 확인한다.
방법: 탐색 노드 (slot_search_node.on_scan / on_image) 와 같은 순서: 출발 = CRUISE 때 odom, 스캔 -> LidarView,
      영상 0.2 s 마다 -> LineMap.add (이웃 원통 상자 + 물체 가림) -> lines -> fuse. 지도를 세 가지로 동시에 만든다:
        node   = 노드와 같음 (물체 뒤를 높이 1.0 m 로 가림)
        h0.20  = 물체 높이 0.20 m 로 가림 (종이 블럭 실제 높이 약 19 cm)
        none   = 물체 가림 없음 (원통 상자만)
      1 초마다 지도마다 나눔 선 위치 (차선 방향, 출발 기준 mm), 기억한 나눔 선 (DividerMemory, 2 번 이상 본 것) 과
      size_free 결과 (칸 / 이유) 를 한 줄씩 출력.
      ROS 노드는 안 띄움 (패키지 코드만 import). bag 읽기는 bag_video.py
실행: cd ~/pinky_wall_parking && source install/setup.bash &&
      PYTHONNOUSERSITE=1 python3 tools/real/divider_check.py ~/bags/20261207_1635_AC_B_r_3 [--laser-yaw -2.2]
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import argparse                                                                     # 인자
import math                                                                         # 각도
import os                                                                           # 경로
import sys                                                                          # bag_video 경로

# --- 외부 라이브러리 ---------------------------------------------------------------
import cv2                                                                          # 영상 풀기
import numpy as np                                                                  # 배열

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bag_video as bv                                                              # noqa: E402  bag 읽기
from pinky_wall_parking_maneuver.obstacles import body_half                         # noqa: E402  차체 치수
from pinky_wall_parking_maneuver.obstacles import ObsParams                         # noqa: E402
from pinky_wall_parking_maneuver.occupancy import LidarView                         # noqa: E402
from pinky_wall_parking_maneuver.slot_fusion import classify                        # noqa: E402
from pinky_wall_parking_maneuver.slot_fusion import DividerMemory                   # noqa: E402
from pinky_wall_parking_maneuver.slot_fusion import FusionParams                    # noqa: E402
from pinky_wall_parking_maneuver.slot_fusion import frame                           # noqa: E402
from pinky_wall_parking_maneuver.slot_fusion import fuse                            # noqa: E402
from pinky_wall_parking_vision.line_map import LineMap                              # noqa: E402


def compose(a, b):
    """Return pose a o b (ros_helpers.compose, here without ROS)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]


def relative(a, b):
    """Return pose b seen from pose a (ros_helpers.relative)."""
    dx, dy, c, s = b[0] - a[0], b[1] - a[1], math.cos(a[2]), math.sin(a[2])
    return (c * dx + s * dy, -s * dx + c * dy, b[2] - a[2])


KINDS = (("node", 1.0), ("h0.20", 0.20), ("none", None))                            # 지도 이름, 가림 높이


def main():
    ap = argparse.ArgumentParser(description="탐색 구간 카메라 지도의 칸 나눔 선 확인 (가림 처리 비교)")
    ap.add_argument("bag")
    ap.add_argument("--laser-yaw", type=float, default=-2.2, help="라이다 장착 yaw 보정 deg (launch 로그 값)")
    ap.add_argument("--camera", default=None, help="카메라 파일 (기본 vision config/camera_pinky1.yaml)")
    a = ap.parse_args()
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cam = a.camera or os.path.join(repo, "src/pinky_wall_parking_vision/config/camera_pinky1.yaml")
    ev, tfs = bv.load(os.path.expanduser(a.bag).rstrip("/"))
    od = np.array(ev["odom"])
    od[:, 3] = np.unwrap(od[:, 3])
    cruise = [t for t, s in ev["search"] if s == "CRUISE"]
    if not cruise:
        raise SystemExit("탐색 시작 (CRUISE) 없음")
    t_end = next((t for t, s in ev["search"] if t > cruise[0] and s in ("STOP", "FAIL")), od[-1, 0]) + 0.5

    def pose(t):
        return tuple(float(np.interp(t, od[:, 0], od[:, i])) for i in (1, 2, 3))
    start = pose(cruise[0])
    op, fp = ObsParams(), FusionParams(size_free=True)
    view = LidarView(op)
    maps = {k: LineMap.with_camera(cam, 0.005) for k, _ in KINDS}
    mems = {k: DividerMemory(fp) for k, _ in KINDS}                                 # 본 나눔 선 기억 (노드 size_free 와 같음)
    mounts, scans, img_t, last_print = {}, 0, -1e9, -1e9
    events = sorted([(t, "scan", s) for t, s in ev["scan"]] + [(t, "img", d) for t, d in ev["img"]], key=lambda q: q[0])
    print(f"[divider] 구간 {t_end - cruise[0]:.1f} s, 카메라 {cam}", flush=True)
    for t, kind, data in events:
        if t < cruise[0] or t > t_end:
            continue
        if kind == "scan":
            st, fr, a0, da, rmin, rmax, r = data
            if fr not in mounts:
                m = bv.mount(tfs, fr)
                mounts[fr] = (m[0], m[1], m[2] + math.radians(a.laser_yaw))
            sensor = compose(relative(start, pose(st)), mounts[fr])
            ang = sensor[2] + a0 + da * np.arange(len(r))
            ok = np.isfinite(r) & (r >= rmin) & (r <= rmax)
            view.update(np.column_stack([sensor[0] + r[ok] * np.cos(ang[ok]), sensor[1] + r[ok] * np.sin(ang[ok])]),
                        sensor[:2])
            scans += 1
            continue
        if scans < 3 or t - img_t < 0.2:
            continue
        img_t = t
        st, jpg = bv.dec_image(data)
        bgr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb, odom = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), relative(start, pose(st))
        (hl, hw, _), cars = body_half(op), view.pucks()
        boxes = [(*relative(odom, (*c, 0.0))[:2], 0.0, hl, hw) for c in cars]
        out = []
        for name, tall in KINDS:
            occl = [] if tall is None else view.occluders(odom, tall)
            maps[name].add(rgb, odom, boxes + occl)
            lines, diag = maps[name].lines(), {}
            mems[name].update(lines, odom)
            got = fuse(lines, cars, odom, fp, diag=diag, occ=view.occupied(), mem=mems[name])
            fr_ = frame(lines, odom, fp)
            divs = []
            if fr_ is not None:
                e, n, t0, _ = fr_
                _, per = classify(lines, e, n, t0, fp)
                divs = sorted(round(s * 1000) for s, ta, tb in per if tb > 0.0 and ta < fp.wid_max)
            res = (f"칸 {got[0].length * 1000:.0f}x{got[0].width * 1000:.0f} @ ({got[0].cx * 1000:.0f},"
                   f"{got[0].cy * 1000:.0f})" if got else diag.get("reason", "-"))
            mem = sorted(round(s * 1000) for s in mems[name].divs(fr_[0])) if fr_ is not None else []
            out.append(f"{name}: 나눔 선 {divs} 기억 {mem} {res}")
        if t - last_print >= 1.0:
            last_print = t
            print(f"t {t - cruise[0]:5.1f} s 로봇 x {odom[0] * 1000:5.0f} | " + " | ".join(out), flush=True)
    print("[divider] 끝 (나눔 선 = 차선 방향 위치 mm, 출발 기준. 칸 = size_free 로 찾은 칸)")


if __name__ == "__main__":
    main()
