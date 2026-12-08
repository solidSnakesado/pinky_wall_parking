"""tools/real/bag_draw.py - bag 영상 (bag_video) 의 그리기 도구: 색, 한글 상태 이름, 글자, 좌표 -> 화면

역할: 위에서 본 판 그리기 (View: odom m -> 왼쪽 판 px, 10 cm 격자, rect: 사각형), 글자 (Writer: 한글은 PIL + 한글 글꼴
      (fc-match), 없으면 OpenCV 영어), 상태 이름 -> 한글 이름과 하는 일 (state_ko), 계획 경로를 전진·후진 구간으로
      나누기 (path_segments) 와 지금 위치 (track), 영상에 담을 시간 구간 (drive_span).
실행: 라이브러리 (bag_video 에서 호출).
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math                                                                         # 각도
import os                                                                           # 글꼴 파일
import subprocess                                                                   # fc-match

# --- 외부 라이브러리 ---------------------------------------------------------------
import cv2                                                                          # 그리기
import numpy as np                                                                  # 배열

# --- 같은 폴더 도구 -----------------------------------------------------------------
from bag_decode import compose                                                      # 자세 곱 (pose_math)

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


def drive_span(ev, first, last, before=1.0, after=3.0):
    """Return (start, end): from 1 s before the first move command to 3 s after parking ends (DONE / FAIL)."""
    moves = [t for t, (v, w) in ev["cmd"] if abs(v) > 1e-3 or abs(w) > 1e-3]
    if not moves:
        return first, last
    start = max(first, moves[0] - before)
    ends = [t for t, st in ev["park"] if t > start and st.split(" ")[0] in ("DONE", "FAIL")]
    ends = ends or [t for t, st in ev["search"] if t > start and st == "FAIL"] or [moves[-1]]
    return start, min(last, ends[0] + after)
