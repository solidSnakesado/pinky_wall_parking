#!/usr/bin/env python3
"""tools/real/bag_video.py - 실물 주행 bag 을 위에서 본 영상 (mp4) 으로: 라이다, 자취, 차체, 칸, 경로, 상태, 카메라

역할: 주행이 끝난 bag (ros2 bag record, MCAP) 하나를 읽어, rviz 를 녹화한 것처럼 한 화면 영상으로 만든다.
      화면 가림·창 위치와 무관하고, 지난 회차 bag 에도 쓸 수 있다. ROS 없이 동작 (numpy, OpenCV 만).
화면: 왼쪽 = odom 좌표 위에서 본 판 (10 cm 격자, 주행 전체가 들어가게 고정)
        라이다 지금 스캔 (빨강), 지나온 자취 (파랑), 지금 차체 (흰 사각형 + 앞 방향), 탐색이 확정한 칸 (노랑 사각형,
        goal_size 가 있으면 그 크기), 주차 계획 경로 (초록), 이웃 물체 격자 goal_occ (주황, 있으면)
      오른쪽 위 = 카메라 영상, 오른쪽 아래 = 시각, 탐색·주차 상태 (한글 이름 + 하는 일, 바뀐 뒤 지난 초),
      계획 경로 지금 구간 (몇 번째 / 전체, 전진·후진), 속도 명령. 경로는 전진 초록·후진 분홍, 지금 구간 굵게,
      한글은 PIL + 한글 글꼴 (fc-match), 없으면 영어 상태 이름
방법: bag 읽기 = bag_decode (MCAP·CDR 을 직접 풂, bag_read), 그리기 도구 = bag_draw.
      라이다 점 = 스캔 시각의 odom 자세 (보간) x /tf_static 의 base_footprint -> 라이다 프레임.
      영상 시간 = bag 시간 그대로 (fps 장/초, --speed 로 빨리 감기). 끝에 ffmpeg 가 있으면 h264 로 다시 압축 (작고 어디서나 재생)
실행: python3 tools/real/bag_video.py ~/bags/20261207_1445_AC_B_r_1            (-> 같은 폴더 이름 + _video.mp4)
      python3 tools/real/bag_video.py <bag 폴더> -o 출력.mp4 --fps 10 --speed 2 [--full | --start 0 --end 0]
      기본은 움직이기 시작 1 초 전부터 주차가 끝난 (DONE / FAIL) 3 초 뒤까지만
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import argparse                                                                     # 인자
import math                                                                         # 각도
import os                                                                           # 경로
import shutil                                                                       # ffmpeg 찾기
import subprocess                                                                   # ffmpeg 다시 압축
import sys                                                                          # 같은 폴더 도구 경로

# --- 외부 라이브러리 ---------------------------------------------------------------
import cv2                                                                          # 그리기, 영상
import numpy as np                                                                  # 배열

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bag_decode import compose                                                      # noqa: E402  자세 곱 (pose_math)
from bag_decode import dec_image                                                    # noqa: E402  영상 풀기
from bag_decode import latest                                                       # noqa: E402  시각 t 의 값
from bag_decode import load                                                         # noqa: E402  bag 읽기
from bag_decode import mount                                                        # noqa: E402  라이다 장착 자세
from bag_decode import odom_at                                                      # noqa: E402  시각 t 의 odom
from bag_draw import BODY_W                                                         # noqa: E402  차체 반폭
from bag_draw import BODY_X                                                         # noqa: E402  차체 앞뒤
from bag_draw import COL                                                            # noqa: E402  색
from bag_draw import drive_span                                                     # noqa: E402  영상 구간
from bag_draw import H                                                              # noqa: E402  영상 높이
from bag_draw import MAP                                                            # noqa: E402  왼쪽 판 크기
from bag_draw import PARK_KO                                                        # noqa: E402  주차 상태 이름
from bag_draw import path_segments                                                  # noqa: E402  경로 구간
from bag_draw import rect                                                           # noqa: E402  사각형
from bag_draw import SEARCH_KO                                                      # noqa: E402  탐색 상태 이름
from bag_draw import state_ko                                                       # noqa: E402  상태 -> 한글
from bag_draw import track                                                          # noqa: E402  경로 위 지금 위치
from bag_draw import View                                                           # noqa: E402  좌표 -> 화면
from bag_draw import W                                                              # noqa: E402  영상 폭
from bag_draw import Writer                                                         # noqa: E402  글자


def render(ev, tf_static, out, fps, speed, t_start, t_end, full=False):
    tx = Writer()
    od = np.array(ev["odom"])
    od[:, 3] = np.unwrap(od[:, 3])
    if full:
        t0 = od[0, 0] + t_start
        t1 = (od[-1, 0] if t_end <= 0 else od[0, 0] + t_end)
    else:
        t0, t1 = drive_span(ev, od[0, 0], od[-1, 0])
    print(f"[bag_video] 영상 구간: 첫 odom 뒤 {t0 - od[0, 0]:.1f} ~ {t1 - od[0, 0]:.1f} s", flush=True)
    xs, ys = list(od[:, 1]), list(od[:, 2])
    for _, g in ev["goal"]:
        xs.append(g[0])
        ys.append(g[1])
    view = View(xs, ys)
    lidar = {}                                                                      # 프레임 -> 장착 자세
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        raise SystemExit(f"영상 파일을 못 엶: {out}")
    trail, n, step = [], 0, speed / fps
    path_t, segs, prog = None, [], 0                                                # 계획 경로 구간, 지금 위치
    t = t0
    while t <= t1:
        img = np.zeros((H, W, 3), np.uint8)
        view.grid(img)
        pose = odom_at(od, t)
        trail.append(view.px(pose[0], pose[1]))
        if len(trail) > 1:
            cv2.polylines(img, [np.array(trail, np.int32)], False, COL["trail"], 2, cv2.LINE_AA)
        occ, _ = latest(ev["occ"], t)
        for x, y in occ or []:
            cv2.circle(img, view.px(x, y), 2, COL["occ"], -1)
        goal, _ = latest(ev["goal"], t)
        if goal is not None:
            size, _ = latest(ev["size"], t)
            ln, wd = (size[0], size[1]) if size else (0.23, 0.12)
            rect(view, img, goal, (-ln / 2, ln / 2), wd / 2, COL["slot"], 2)
        search, ts_s = latest(ev["search"], t)
        park, ts_p = latest(ev["park"], t)
        path, tp = latest(ev["path"], t)
        gear = None                                                                 # (몇 번째, 전체, 방향)
        if path:
            if tp != path_t:                                                        # 새 계획 경로
                path_t, segs, prog = tp, path_segments(path), 0
            if park in ("DRIVE", "ALIGN"):
                prog = track(path, prog, pose)
            k = next((j for j, (_, a, b) in enumerate(segs) if a <= prog <= b), 0)
            for j, (d, a, b) in enumerate(segs):                                   # 전진 초록, 후진 분홍, 지금 구간 굵게
                pts = np.array([view.px(x, y) for x, y, _ in path[a:b + 1]], np.int32)
                cv2.polylines(img, [pts], False, COL["path"] if d > 0 else COL["rev"], 4 if j == k else 1,
                              cv2.LINE_AA)
            if segs:
                gear = (k + 1, len(segs), segs[k][0])
        scan, ts = latest(ev["scan"], t)
        if scan is not None and t - ts < 0.5:
            st, frame, a0, da, rmin, rmax, r = scan
            if frame not in lidar:
                lidar[frame] = mount(tf_static, frame)
            sensor = compose(odom_at(od, st), lidar[frame])
            a = sensor[2] + a0 + da * np.arange(len(r))
            ok = np.isfinite(r) & (r > rmin) & (r < min(rmax, 2.0))
            for x, y in zip(sensor[0] + r[ok] * np.cos(a[ok]), sensor[1] + r[ok] * np.sin(a[ok])):
                c = view.px(x, y)
                if c[0] < MAP - 2:                                                  # 오른쪽 글자 칸에는 안 그림
                    cv2.circle(img, c, 2, COL["scan"], -1)
        rect(view, img, pose, BODY_X, BODY_W, COL["body"], 2)
        nose = compose(pose, (BODY_X[1] + 0.03, 0.0, 0.0))
        cv2.arrowedLine(img, view.px(pose[0], pose[1]), view.px(nose[0], nose[1]), COL["body"], 2, cv2.LINE_AA)
        cv2.line(img, (MAP, 0), (MAP, H), (90, 90, 90), 1)
        jpg, _ = latest(ev["img"], t)
        if jpg is not None:
            _, raw = dec_image(jpg)
            cam = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if cam is not None:
                img[10:10 + 405, MAP + 10:MAP + 10 + 540] = cv2.resize(cam, (540, 405))
        cmd, _ = latest(ev["cmd"], t)
        x0, y0, dim = MAP + 15, 448, (170, 170, 170)
        if tx.ko:
            s_name, s_what = state_ko(SEARCH_KO, search)
            p_name, p_what = state_ko(PARK_KO, park)
            tx.add(f"시각 {t - t0:6.1f} s   (x{speed:g})", (x0, y0))
            tx.add(f"탐색: {s_name}" + (f"   {t - ts_s:.1f} s 째" if search else ""), (x0, y0 + 42), 24)
            tx.add(s_what, (x0 + 20, y0 + 70), 18, dim)
            tx.add(f"주차: {p_name}" + (f"   {t - ts_p:.1f} s 째" if park else ""), (x0, y0 + 112), 24)
            tx.add(p_what, (x0 + 20, y0 + 140), 18, dim)
            if gear:
                tx.add(f"계획 경로: 구간 {gear[0]} / {gear[1]}  " + ("전진" if gear[2] > 0 else "후진")
                       + ("" if park in ("DRIVE", "ALIGN") else "  (아직 출발 전)" if park in ("PLAN", "READY") else ""),
                       (x0, y0 + 182), 22, COL["path"] if gear[2] > 0 else COL["rev"])
            if cmd is not None:
                tx.add(f"속도 명령  앞뒤 {cmd[0] * 1000:+4.0f} mm/s   회전 {math.degrees(cmd[1]):+5.1f} deg/s",
                       (x0, y0 + 218), 20)
            tx.add("빨강 라이다   파랑 지나온 자취   흰 사각형 로봇 (점 = 앞)   노랑 찾은 칸   주황 이웃 물체",
                   (10, H - 30), 16)
            tx.add("계획 경로: 초록 전진 · 분홍 후진 · 굵은 선 = 지금 구간   격자 10 cm",
                   (10, H - 8), 16)
        else:
            tx.add(f"t {t - t0:6.1f} s   (x{speed:g})", (x0, y0))
            tx.add(f"search: {search or '-'}" + (f"  ({t - ts_s:.1f} s)" if search else ""), (x0, y0 + 40))
            tx.add(f"park:   {park or '-'}" + (f"  ({t - ts_p:.1f} s)" if park else ""), (x0, y0 + 80))
            if cmd is not None:
                tx.add(f"cmd v {cmd[0] * 1000:+5.0f} mm/s  w {math.degrees(cmd[1]):+5.1f} deg/s", (x0, y0 + 120), 19)
            tx.add("red lidar | blue trail | yellow slot | green path | orange object cells | grid 10 cm",
                   (10, H - 12), 14)
        tx.draw(img)
        writer.write(img)
        n += 1
        if n % 100 == 0:
            print(f"[bag_video] {n} 장 ({t - t0:.0f} / {t1 - t0:.0f} s)", flush=True)
        t += step
    writer.release()
    return n


def main():
    ap = argparse.ArgumentParser(description="실물 주행 bag -> 위에서 본 영상 (mp4)")
    ap.add_argument("bag", help="bag 폴더 (ros2 bag record -o 로 만든 것)")
    ap.add_argument("-o", "--out", help="출력 mp4 (기본: bag 폴더 이름 + _video.mp4, bag 폴더 옆)")
    ap.add_argument("--fps", type=float, default=10.0, help="영상 장/초 (기본 10)")
    ap.add_argument("--speed", type=float, default=1.0, help="빨리 감기 배수 (기본 1 = 실제 시간)")
    ap.add_argument("--full", action="store_true",
                    help="bag 전체 (기본: 움직이기 시작 1 초 전 ~ 주차 끝 (DONE / FAIL) 3 초 뒤만)")
    ap.add_argument("--start", type=float, default=0.0, help="--full 일 때 첫 odom 뒤 몇 초부터 (기본 0)")
    ap.add_argument("--end", type=float, default=0.0, help="--full 일 때 첫 odom 뒤 몇 초까지 (기본 0 = 끝까지)")
    a = ap.parse_args()
    bag = os.path.abspath(os.path.expanduser(a.bag)).rstrip("/")
    out = a.out or bag + "_video.mp4"
    print(f"[bag_video] 읽는 중: {bag}", flush=True)
    ev, tf_static = load(bag)
    print(f"[bag_video] odom {len(ev['odom'])}, 스캔 {len(ev['scan'])}, 영상 {len(ev['img'])}, 상태 "
          f"{len(ev['search'])}+{len(ev['park'])}, 경로 {len(ev['path'])}, 칸 {len(ev['goal'])}", flush=True)
    tmp = out + ".mp4v.mp4"
    n = render(ev, tf_static, tmp, a.fps, a.speed, a.start, a.end, a.full or a.start > 0 or a.end > 0)
    ff = shutil.which("ffmpeg")
    if ff and subprocess.run([ff, "-nostdin", "-loglevel", "error", "-y", "-i", tmp, "-c:v", "libx264", "-preset",
                              "veryfast", "-crf", "28", "-pix_fmt", "yuv420p", out]).returncode == 0:
        os.remove(tmp)
    else:
        os.replace(tmp, out)                                                        # ffmpeg 없으면 mp4v 그대로
    print(f"[bag_video] 저장: {out} ({n} 장, {os.path.getsize(out) / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
