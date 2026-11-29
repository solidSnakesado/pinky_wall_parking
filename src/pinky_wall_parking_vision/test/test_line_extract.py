"""src/pinky_wall_parking_vision/test/test_line_extract.py - line_extract 단위 시험 (바닥·선 색과 관계없이 대비로 검출)

역할: test_line_slot 의 합성 영상 (칸 옆 200 mm, 차선을 따라) 을 바닥·선 색만 바꿔 그려 대비 기준 검출을 확인한다.
      - 흰 바닥 + 파란 선 / 흰 바닥 + 검은 선 / 검은 바닥 + 흰 선 / 회색 바닥 + 노란 선 / 짙은 초록 바닥 + 흰 선:
        차선 쪽 선 (-0.14) 과 연석 선 (-0.26) 을 거리 3 mm, 각도 1 deg 안으로 찾음
      - 색 방식 (mode color, 이전) 은 흰 바닥 + 파란 선만 찾고 검은 / 흰 선은 하나도 못 찾음
      - 바닥의 검은 사각형 110 x 120 mm (핑키 차체 정도의 넓은 덩어리, 시야 안) 는 필터 폭 (30 mm) 보다 넓어 선이 아님.
        시야 가장자리에 걸쳐 잘린 덩어리는 가는 띠로 보일 수 있음 (가장자리를 따라 가는 선과 구분 불가, 선을 살리는 쪽)
      - polarity auto: 밝은 바닥 = dark, 어두운 바닥 = bright
실행: cd ~/pinky_wall_parking && python3 -m pytest -q src/pinky_wall_parking_vision/test/test_line_extract.py
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math                                                                         # 각도

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np                                                                  # 배열
import test_line_slot                                                               # 장면 선 (바꿔 그리기)
from test_line_slot import render                                                   # 합성 영상 (같은 폴더)

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_vision.line_extract import detect                           # 시험 대상
from pinky_wall_parking_vision.line_extract import ExtractParams                    # 대비 / 색
from pinky_wall_parking_vision.line_extract import polarity_of                      # 극성

POSE = (0.1, 0.0, 0.0)                                                              # 차선을 따라, 칸 옆 200 mm
BLUE, BLACK, WHITE = (26.0, 77.0, 204.0), (25.0, 25.0, 25.0), (235.0, 235.0, 235.0)
SCENES = {"white+blue": (BLUE, WHITE), "white+black": (BLACK, WHITE), "black+white": (WHITE, BLACK),
          "gray+yellow": ((242.0, 194.0, 13.0), (110.0, 110.0, 110.0)),
          "green+white": (WHITE, (30.0, 70.0, 40.0))}                               # 선, 바닥


def lane_and_curb(lines):
    """Return True if both the lane line (-0.14) and the curb line (-0.26) are found within 3 mm and 1 deg."""
    found = [(math.degrees(th), d if th < math.pi / 2 else -d) for th, d, _, _ in lines]
    for want in (-0.14, -0.26):
        best = min(found, key=lambda f: abs(f[1] - want), default=None)
        if best is None or abs(best[1] - want) >= 0.003 or min(best[0], 180 - best[0]) >= 1.0:
            return False
    return True


def test_contrast_finds_lines_any_colors():
    for name, (line, floor) in SCENES.items():
        assert lane_and_curb(detect(render(POSE, line=np.array(line), floor=np.array(floor)))[1]), name


def test_color_mode_only_blue():
    xp = ExtractParams(mode="color")
    assert lane_and_curb(detect(render(POSE), xp=xp)[1])
    for line, floor in (SCENES["white+black"], SCENES["black+white"]):
        assert detect(render(POSE, line=np.array(line), floor=np.array(floor)), xp=xp)[1] == []


def test_wide_blob_is_not_a_line(monkeypatch):
    monkeypatch.setattr(test_line_slot, "LINES", [((0.345, -0.05), (0.455, -0.05))])  # 길이 110 + 폭 = 120 mm
    _, lines, top = detect(render(POSE, width=0.110, line=np.array(BLACK)))
    assert lines == [] and not top.any()


def test_auto_polarity():
    xp = ExtractParams()
    assert polarity_of(235, xp) == "dark" and polarity_of(25, xp) == "bright"
    assert polarity_of(235, ExtractParams(polarity="both")) == "both"
