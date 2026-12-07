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
방법: MCAP 레코드를 직접 읽음 (압축 없는 청크. zstd / lz4 는 그 파이썬 모듈이 있으면 풂). 메시지는 CDR 을 직접 풂
      (LaserScan, Odometry, String, Path, PoseStamped, Vector3Stamped, PoseArray, CompressedImage, Twist, TFMessage).
      라이다 점 = 스캔 시각의 odom 자세 (보간) x /tf_static 의 base_footprint -> 라이다 프레임.
      영상 시간 = bag 시간 그대로 (fps 장/초, --speed 로 빨리 감기). 끝에 ffmpeg 가 있으면 h264 로 다시 압축 (작고 어디서나 재생)
실행: python3 tools/real/bag_video.py ~/bags/20261207_1445_AC_B_r_1            (-> 같은 폴더 이름 + _video.mp4)
      python3 tools/real/bag_video.py <bag 폴더> -o 출력.mp4 --fps 10 --speed 2 [--full | --start 0 --end 0]
      기본은 움직이기 시작 1 초 전부터 주차가 끝난 (DONE / FAIL) 3 초 뒤까지만
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import argparse                                                                     # 인자
import glob                                                                         # mcap 파일 찾기
import math                                                                         # 각도
import os                                                                           # 경로
import shutil                                                                       # ffmpeg 찾기
import struct                                                                       # 바이트 풀기
import subprocess                                                                   # ffmpeg 다시 압축

# --- 외부 라이브러리 ---------------------------------------------------------------
import cv2                                                                          # 그리기, 영상
import numpy as np                                                                  # 배열

BODY_X, BODY_W = (-0.076, 0.042), 0.055                                             # 핑키 외곽 (base_footprint 기준, m)
W, H, MAP = 1280, 720, 720                                                          # 영상 크기, 왼쪽 판 크기 (px)
COL = {"scan": (60, 60, 255), "trail": (255, 160, 80), "body": (240, 240, 240), "slot": (0, 210, 255),
       "path": (120, 230, 0), "rev": (200, 90, 255),
       "occ": (0, 140, 255), "grid": (60, 60, 60), "text": (235, 235, 235)}  # BGR


# 상태 이름 -> (한글 이름, 지금 하는 일). 탐색 = slot_search 노드, 주차 = slot_parallel 노드
SEARCH_KO = {"IDLE": ("대기", "출발 신호를 기다림"),
             "CRUISE": ("탐색 주행", "선을 따라 천천히 가며 카메라로 빈 칸을 찾음"),
             "STOP": ("칸 확정, 정지", "빈 칸을 찾아 멈추고 칸 위치를 주차 쪽에 넘김"),
             "DONE": ("탐색 끝", "칸을 넘겨줌. 이제 주차 노드가 움직임"),
             "FAIL": ("탐색 실패", "갈 수 있는 거리 안에서 빈 칸을 못 찾고 멈춤")}
PARK_KO = {"IDLE": ("대기", "탐색이 칸을 넘겨주기를 기다림"),
           "OBSERVE": ("주변 관찰", "멈춘 채 라이다로 칸 양옆 이웃 물체를 확인"),
           "PLAN": ("경로 계산", "칸까지 갈 앞뒤 기어 경로를 계산"),
           "READY": ("경로 준비", "경로 계산 끝, 곧 출발"),
           "DRIVE": ("주차 주행", "계산한 경로를 구간마다 앞뒤로 따라감"),
           "ALIGN": ("자세 맞춤", "칸 안에서 위치·각도를 조금씩 고침"),
           "DONE": ("주차 완료", "칸 안에 멈춤"),
           "FAIL": ("주차 실패", "")}


def state_ko(table, state):
    """Return (Korean name with original, description) for a state string such as 'FAIL align limit'."""
    if not state:
        return "-", ""
    key, _, rest = state.partition(" ")
    name, what = table.get(key, (key, ""))
    return f"{name} ({key})", (rest if key == "FAIL" and rest else what)


def find_font():
    """Return a font file that has Hangul, or None."""
    cands = ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]
    try:
        got = subprocess.run(["fc-match", "-f", "%{file}", ":lang=ko"], capture_output=True, text=True,
                             timeout=5).stdout.strip()
        if got:
            cands.insert(0, got)
    except (OSError, subprocess.SubprocessError):
        pass
    return next((c for c in cands if os.path.isfile(c)), None)


class Writer:
    """Draw text lines on a BGR frame: Hangul through PIL + a Korean font, else OpenCV (English only)."""

    def __init__(self):
        self.font, self.ko = {}, False
        path = find_font()
        try:
            from PIL import Image, ImageDraw, ImageFont                             # 있을 때만 (한글)
            if path:
                self.Image, self.ImageDraw, self.ImageFont, self.path, self.ko = Image, ImageDraw, ImageFont, path, True
        except ImportError:
            path = None
        print(f"[bag_video] 글꼴: {path if self.ko else '한글 글꼴 또는 PIL 없음 -> 영어 상태 이름'}", flush=True)
        self.items = []

    def add(self, text, org, size=22, color=(235, 235, 235)):
        self.items.append((text, org, size, color))

    def draw(self, img):
        if self.ko and self.items:
            pil = self.Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            d = self.ImageDraw.Draw(pil)
            for text, (x, y), size, c in self.items:
                if size not in self.font:
                    self.font[size] = self.ImageFont.truetype(self.path, size)
                d.text((x, y - size), text, font=self.font[size], fill=(c[2], c[1], c[0]))
            img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        else:
            for text, org, size, c in self.items:
                cv2.putText(img, text.encode("ascii", "replace").decode(), org, cv2.FONT_HERSHEY_SIMPLEX,
                            size / 32, c, 1, cv2.LINE_AA)
        self.items = []


# --- MCAP --------------------------------------------------------------------------
def _records(b, off, end):
    while off + 9 <= end:
        op, ln = b[off], struct.unpack_from("<Q", b, off + 1)[0]
        yield op, off + 9, ln
        off += 9 + ln


def _string(b, o):
    n = struct.unpack_from("<I", b, o)[0]
    return b[o + 4:o + 4 + n].decode(errors="replace"), o + 4 + n


def _decompress(kind, data, size):
    if kind == "":
        return data
    if kind == "zstd":
        import zstandard                                                            # 있을 때만
        return zstandard.ZstdDecompressor().decompress(data, max_output_size=size)
    if kind == "lz4":
        import lz4.frame                                                            # 있을 때만
        return lz4.frame.decompress(data)
    raise ValueError(f"모르는 압축 {kind}")


def read_mcap(path, topics):
    """Return [(topic, log time s, cdr bytes)] for the wanted topics, in file order."""
    b, chans, out = open(path, "rb").read(), {}, []

    def handle(op, o, ln, buf):
        if op == 4:                                                                 # Channel
            cid = struct.unpack_from("<H", buf, o)[0]
            chans[cid] = _string(buf, o + 4)[0]
        elif op == 5:                                                               # Message
            cid, _, log_t, _ = struct.unpack_from("<HIQQ", buf, o)
            if chans.get(cid) in topics:
                out.append((chans[cid], log_t * 1e-9, buf[o + 22:o + ln]))
        elif op == 6:                                                               # Chunk
            o2 = o + 8 * 3 + 4
            kind, o2 = _string(buf, o2)
            n = struct.unpack_from("<Q", buf, o2)[0]
            size = struct.unpack_from("<Q", buf, o + 16)[0]
            data = _decompress(kind, buf[o2 + 8:o2 + 8 + n], size)
            for r in _records(data, 0, len(data)):
                handle(*r, data)

    for r in _records(b, 8, len(b)):
        if r[0] == 2:                                                               # Data End
            break
        handle(*r, b)
    return out


# --- CDR ---------------------------------------------------------------------------
class Cdr:
    """Little-endian CDR reader (after the 4-byte encapsulation header)."""

    def __init__(self, d):
        self.d, self.o = d, 4

    def align(self, n):
        self.o = 4 + (self.o - 4 + n - 1) // n * n

    def get(self, fmt, n):
        self.align(n)
        v = struct.unpack_from("<" + fmt, self.d, self.o)
        self.o += struct.calcsize("<" + fmt)
        return v

    def string(self):
        n = self.get("I", 4)[0]
        s = self.d[self.o:self.o + n].rstrip(b"\0").decode(errors="replace")
        self.o += n
        return s

    def header(self):
        sec, ns = self.get("iI", 4)
        return sec + ns * 1e-9, self.string()

    def pose(self):
        return self.get("7d", 8)                                                    # x y z qx qy qz qw


def yaw(q):
    qx, qy, qz, qw = q
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def dec_string(d):
    return Cdr(d).string()


def dec_odom(d):
    c = Cdr(d)
    t, _ = c.header()
    c.string()                                                                      # child_frame_id
    p = c.pose()
    return t, p[0], p[1], yaw(p[3:])


def dec_scan(d):
    c = Cdr(d)
    t, frame = c.header()
    a0, _, da, _, _, rmin, rmax = c.get("7f", 4)
    n = c.get("I", 4)[0]
    r = np.frombuffer(c.d, "<f4", n, c.o)
    return t, frame, a0, da, rmin, rmax, r


def dec_pose_stamped(d):
    c = Cdr(d)
    t, _ = c.header()
    p = c.pose()
    return t, (p[0], p[1], yaw(p[3:]))


def dec_path(d):
    c = Cdr(d)
    c.header()
    pts = []
    for _ in range(c.get("I", 4)[0]):
        c.header()
        p = c.pose()
        pts.append((p[0], p[1], yaw(p[3:7])))
    return pts


def path_segments(path):
    """Split a planned path [(x, y, yaw)] into gears: list of (direction +1 forward / -1 reverse, start, end index)."""
    segs, cur, start = [], 0, 0
    for i in range(1, len(path)):
        dx, dy = path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]
        if math.hypot(dx, dy) < 1e-4:
            continue
        d = 1 if dx * math.cos(path[i][2]) + dy * math.sin(path[i][2]) >= 0 else -1
        if cur == 0:
            cur = d
        elif d != cur:
            segs.append((cur, start, i - 1))
            cur, start = d, i - 1
    if cur:
        segs.append((cur, start, len(path) - 1))
    return segs


def track(path, prog, pose, ahead=40):
    """Return the path index the robot is at: nearest point (position + heading) from prog to prog + ahead."""
    best, bi = 1e9, prog
    for i in range(prog, min(len(path), prog + ahead)):
        x, y, a = path[i]
        e = math.hypot(x - pose[0], y - pose[1]) + 0.02 * abs(math.remainder(a - pose[2], 2 * math.pi))
        if e < best:
            best, bi = e, i
    return bi


def dec_vec3_stamped(d):
    c = Cdr(d)
    t, _ = c.header()
    return t, c.get("3d", 8)


def dec_pose_array(d):
    c = Cdr(d)
    t, _ = c.header()
    pts = []
    for _ in range(c.get("I", 4)[0]):
        p = c.pose()
        pts.append((p[0], p[1]))
    return t, pts


def dec_image(d):
    c = Cdr(d)
    t, _ = c.header()
    c.string()                                                                      # format
    n = c.get("I", 4)[0]
    return t, c.d[c.o:c.o + n]


def dec_twist(d):
    c = Cdr(d)
    v = c.get("6d", 8)
    return v[0], v[5]


def dec_tf(d):
    """Return [(parent, child, (x, y, yaw))] of a TFMessage."""
    c, out = Cdr(d), []
    for _ in range(c.get("I", 4)[0]):
        _, parent = c.header()
        child = c.string()
        p = c.pose()
        out.append((parent, child, (p[0], p[1], yaw(p[3:]))))
    return out


# --- 자세 ---------------------------------------------------------------------------
def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2])


def mount(tf_static, frame, base="base_footprint"):
    """Return the 2D pose of frame in base from static transforms (identity if unknown)."""
    parent = {child: (par, p) for par, child, p in tf_static}
    chain, f = [], frame
    while f != base and f in parent and len(chain) < 20:
        chain.append(parent[f][1])
        f = parent[f][0]
    pose = (0.0, 0.0, 0.0)
    for p in reversed(chain):
        pose = compose(pose, p)
    return pose


# --- 읽기 ---------------------------------------------------------------------------
TOPICS = {"/odom", "/scan", "/camera/image_raw/compressed", "/cmd_vel", "/tf_static", "/slot_search/state",
          "/slot_parallel/state", "/slot_parallel/path", "/slot_parallel/goal", "/slot_parallel/goal_size",
          "/slot_parallel/goal_occ"}


def load(bag_dir):
    files = sorted(glob.glob(os.path.join(bag_dir, "*.mcap")))
    if not files:
        raise SystemExit(f"mcap 없음: {bag_dir}")
    msgs = [m for f in files for m in read_mcap(f, TOPICS)]
    msgs.sort(key=lambda m: m[1])
    ev = {k: [] for k in ("odom", "scan", "img", "cmd", "search", "park", "path", "goal", "size", "occ")}
    tf_static = []
    for topic, t, d in msgs:
        if topic == "/odom":
            ev["odom"].append(dec_odom(d))
        elif topic == "/scan":
            ev["scan"].append((t, dec_scan(d)))
        elif topic == "/camera/image_raw/compressed":
            ev["img"].append((t, d))                                                # 풀기는 쓸 때만
        elif topic == "/cmd_vel":
            ev["cmd"].append((t, dec_twist(d)))
        elif topic == "/tf_static":
            tf_static += dec_tf(d)
        elif topic == "/slot_search/state":
            ev["search"].append((t, dec_string(d)))
        elif topic == "/slot_parallel/state":
            ev["park"].append((t, dec_string(d)))
        elif topic == "/slot_parallel/path":
            ev["path"].append((t, dec_path(d)))
        elif topic == "/slot_parallel/goal":
            ev["goal"].append((t, dec_pose_stamped(d)[1]))
        elif topic == "/slot_parallel/goal_size":
            ev["size"].append((t, dec_vec3_stamped(d)[1]))
        elif topic == "/slot_parallel/goal_occ":
            ev["occ"].append((t, dec_pose_array(d)[1]))
    if not ev["odom"]:
        raise SystemExit("odom 없음: 영상을 만들 수 없음")
    return ev, tf_static


def latest(seq, t):
    """Return the value of the last (time, value) at or before t, or None."""
    lo, hi = 0, len(seq)
    while lo < hi:
        mid = (lo + hi) // 2
        if seq[mid][0] <= t:
            lo = mid + 1
        else:
            hi = mid
    return (seq[lo - 1][1], seq[lo - 1][0]) if lo else (None, None)


# --- 그리기 -------------------------------------------------------------------------
class View:
    """World (odom, m) -> pixel in the left map square, fixed for the whole run."""

    def __init__(self, xs, ys, margin=0.25):
        x0, x1, y0, y1 = min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin
        self.k = (MAP - 20) / max(x1 - x0, y1 - y0)                                 # px / m
        self.cx, self.cy = (x0 + x1) / 2, (y0 + y1) / 2

    def px(self, x, y):                                                             # 위 = +x (진행 방향), 왼쪽 = +y
        return int(round(MAP / 2 - (y - self.cy) * self.k)), int(round(MAP / 2 - (x - self.cx) * self.k))

    def grid(self, img, step=0.1):
        half = MAP / 2 / self.k
        for v in np.arange(math.floor((self.cx - half) / step) * step, self.cx + half, step):
            cv2.line(img, self.px(v, self.cy - half), self.px(v, self.cy + half), COL["grid"], 1)
        for v in np.arange(math.floor((self.cy - half) / step) * step, self.cy + half, step):
            cv2.line(img, self.px(self.cx - half, v), self.px(self.cx + half, v), COL["grid"], 1)


def rect(view, img, pose, xs, hw, color, thick=2):
    pts = [compose(pose, (x, y, 0.0)) for x, y in ((xs[0], -hw), (xs[1], -hw), (xs[1], hw), (xs[0], hw))]
    cv2.polylines(img, [np.array([view.px(p[0], p[1]) for p in pts], np.int32)], True, color, thick, cv2.LINE_AA)


def odom_at(od, t):
    i = int(np.clip(np.searchsorted(od[:, 0], t), 1, len(od) - 1))
    a, b = od[i - 1], od[i]
    f = 0.0 if b[0] == a[0] else float(np.clip((t - a[0]) / (b[0] - a[0]), 0.0, 1.0))
    return a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3])


def put(img, text, org, scale=0.6, color=COL["text"]):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def drive_span(ev, first, last, before=1.0, after=3.0):
    """Return (start, end): from 1 s before the first move command to 3 s after parking ends (DONE / FAIL)."""
    moves = [t for t, (v, w) in ev["cmd"] if abs(v) > 1e-3 or abs(w) > 1e-3]
    if not moves:
        return first, last
    start = max(first, moves[0] - before)
    ends = [t for t, st in ev["park"] if t > start and st.split(" ")[0] in ("DONE", "FAIL")]
    ends = ends or [t for t, st in ev["search"] if t > start and st == "FAIL"] or [moves[-1]]
    return start, min(last, ends[0] + after)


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
