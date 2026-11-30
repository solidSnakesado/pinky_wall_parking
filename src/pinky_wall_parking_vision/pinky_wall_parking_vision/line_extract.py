"""src/pinky_wall_parking_vision/pinky_wall_parking_vision/line_extract.py - 바닥 칸 선 픽셀 뽑기 (대비 / 색) + 한 장 검출

역할: 앞 카메라 영상에서 바닥 칸 선을 위에서 본 격자 (line_slot.top_view) 의 선 칸 마스크로 뽑는다. ROS 미사용.
방법: (차선 검출의 표준 구성: 바닥 역투영 (IPM) -> 가는 띠 형태 필터 -> 문턱)
      mode contrast (기본): 바닥과 선의 색에 관계없이 밝기 대비만으로 찾는다
        1. 회색조 영상을 바닥 격자로 역투영 (가장 가까운 픽셀, 색 방식 마스크와 같은 격자): 바닥 좌표에서 선 폭이
           거리와 관계없이 일정 (선형 보간은 먼 선을 번지게 해 Hough 조각이 기울어짐).
           화면 밖 칸은 가장 가까운 화면 안 칸의 값, 이웃 차 칸은 바닥 밝기로 채우고 그 칸의 필터 응답은 버림:
           시야 가장자리에 잘린 넓은 덩어리 (판 밖 바닥의 쐐기 끝) 가 가는 띠로 보이지 않음. 이웃 차 칸까지 가까운 값으로
           채우면 차에 닿은 선이 차 쪽으로 늘어나 넓어짐. 한계: 시야 가장자리를 따라 가는 선은 못 찾음
        2. top-hat (주변보다 밝은 가는 띠) / black-hat (어두운 가는 띠), 필터 폭 line_max:
           그보다 넓은 덩어리 (검은 핑키 차체, 큰 그림자, 판 바깥) 는 선이 아님.
           넓은 덩어리의 경계 (가는 띠를 지운 그림에서 step 칸 안에 밝기가 contrast_min 이상 바뀌는 곳) 의 응답은 버림:
           격자에 비스듬한 경계 (판 가장자리) 의 계단 칸이 점선처럼 남아 직선으로 잡히던 것을 막음 (step 0 = 끔)
        3. 문턱 = max(contrast_min, half x 가장 뚜렷한 선 대비 (보인 칸 peak_pct 백분위)) 이상 = 선:
           대비가 큰 선 (흰 / 검정) 도 선 가장자리의 섞인 픽셀까지 넓어지지 않음 (반값 폭).
           polarity auto = 바닥 밝기로 정함 (밝은 바닥 = 어두운 선, 어두운 바닥 = 밝은 선), dark / bright / both 고정 가능.
           바닥 밝기 = 로봇 바로 앞 주행 경로 (앞 ref_x, 좌우 ref_y) 의 중간 밝기 (비어 있으면 보인 칸 전체):
           시야 전체 중간값은 판 밖 방 바닥이 절반을 넘으면 뒤집힘 (검은 판 시뮬, 칸 쪽으로 돌 때)
      mode color: 채도 높은 파란 픽셀 (line_slot.line_mask, 이전 방식, 비교용)
      이웃 차 (boxes, 라이다 OBB) 가 덮는 픽셀은 두 방식 모두 뺀다 (line_slot.occluder_mask)
      영상은 맨 앞에서 cam.rectify 로 렌즈 왜곡을 편다 (실물 보정 파일, 시뮬 카메라는 그대로)
실행: 라이브러리 (line_map.LineMap.add, test_line_extract / test_line_slot 에서 호출)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
from dataclasses import dataclass                                                   # 파라미터 묶음

# --- 외부 라이브러리 ---------------------------------------------------------------
import cv2                                                                          # 색 변환, 형태 필터
import numpy as np                                                                  # 배열

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_vision.camera_model import Camera                           # 카메라 모델
from pinky_wall_parking_vision.line_slot import find_slots                          # 칸 조건
from pinky_wall_parking_vision.line_slot import fit_lines                           # 직선 검출
from pinky_wall_parking_vision.line_slot import line_mask                           # 파란 픽셀 (color)
from pinky_wall_parking_vision.line_slot import LineParams                          # 검출 파라미터
from pinky_wall_parking_vision.line_slot import occluder_mask                       # 이웃 차 영역
from pinky_wall_parking_vision.line_slot import top_view                            # 바닥 역투영


@dataclass
class ExtractParams:
    mode: str = "contrast"                                                          # contrast / color
    polarity: str = "auto"                                                          # auto / dark / bright / both
    line_max: float = 0.030                                                         # 선 최대 폭 = 필터 폭 (m)
    contrast_min: int = 40                                                          # 선 대비 최소 (회색조, 0~255)
    ref_x: tuple = (0.10, 0.25)                                                     # 극성 기준 영역: 앞 (m)
    ref_y: float = 0.05                                                             # 극성 기준 영역: 좌우 (m)
    half: float = 0.35                                                              # 문턱 = 가장 뚜렷한 선 대비의 이 비율
    step: int = 5                                                                   # 넓은 덩어리 경계 판정 창 (칸, 0 = 끔)
    peak_pct: float = 99.5                                                          # 가장 뚜렷한 선 대비 (보인 칸 백분위)


def polarity_of(floor, xp):
    """Return 'dark' (dark lines on a light floor) or 'bright' from the median floor brightness (0~255)."""
    if xp.polarity != "auto":
        return xp.polarity
    return "dark" if floor >= 128 else "bright"


def line_top(rgb, occ, cam, lp, xp):
    """Return the uint8 top-view mask (255 = line cell) of one RGB image; occ = pixels covered by neighbor cars."""
    rgb = cam.rectify(rgb)                                                          # 렌즈 왜곡 펴기 (없으면 그대로)
    if xp.mode == "color":
        mask = line_mask(rgb, lp)
        mask[occ > 0] = 0
        return top_view(mask, cam, lp)
    gray = top_view(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cam, lp)
    seen = top_view(np.full(occ.shape, 255, np.uint8), cam, lp) > 0                 # 화면 안 바닥 칸
    cars = top_view(occ, cam, lp) > 0                                               # 이웃 차 칸
    hidden = cars | ~seen
    r0, r1 = int((lp.side - xp.ref_y) / lp.res), int((lp.side + xp.ref_y) / lp.res) + 1
    c0, c1 = int(xp.ref_x[0] / lp.res), int(xp.ref_x[1] / lp.res) + 1
    ref = gray[r0:r1, c0:c1][~hidden[r0:r1, c0:c1]]                                 # 로봇 바로 앞 주행 경로
    floor = np.median(ref) if ref.size else (np.median(gray[~hidden]) if (~hidden).any() else 0)  # 바닥 밝기
    gray[cars] = floor                                                              # 이웃 차 = 바닥 (차에 닿은 선을 늘리지 않음)
    if (~seen).any() and seen.any():                                                # 화면 밖 = 가장 가까운 화면 안 칸 값
        lab = cv2.distanceTransformWithLabels((~seen).astype(np.uint8), cv2.DIST_L2, 3,
                                              labelType=cv2.DIST_LABEL_PIXEL)[1]
        src = np.zeros(lab.max() + 1, gray.dtype)
        src[lab[seen]] = gray[seen]
        gray = src[lab]
    k = int(xp.line_max / lp.res) | 1                                               # 필터 폭 (칸, 홀수)
    kernel, box = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)), np.ones((xp.step, xp.step), np.uint8)
    pol = polarity_of(floor, xp)
    resp = np.zeros_like(gray)
    for want, op in (("dark", cv2.MORPH_CLOSE), ("bright", cv2.MORPH_OPEN)):
        if pol in (want, "both"):
            base = cv2.morphologyEx(gray, op, kernel)                               # 가는 띠를 지운 바닥
            hat = cv2.absdiff(gray, base)                                           # black-hat / top-hat
            if xp.step > 0:                                                         # 넓은 덩어리의 경계는 선이 아님
                hat[cv2.morphologyEx(base, cv2.MORPH_GRADIENT, box) >= xp.contrast_min] = 0
            resp = np.maximum(resp, hat)
    resp[hidden] = 0
    thr = max(xp.contrast_min, xp.half * np.percentile(resp[~hidden], xp.peak_pct)) if (~hidden).any() else 255
    top = np.where(resp >= thr, 255, 0).astype(np.uint8)
    return top


def detect(rgb, cam=None, lp=None, boxes=None, xp=None):
    """Return (SlotRect list, merged lines, top-view mask) for one RGB image (boxes = neighbor cars, base)."""
    cam, lp, xp = cam or Camera(), lp or LineParams(), xp or ExtractParams()
    occ = occluder_mask(boxes or [], cam, lp)
    top = line_top(rgb, occ, cam, lp, xp)
    lines = fit_lines(top, lp)
    return find_slots(lines, lp), lines, top
