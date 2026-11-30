"""src/pinky_wall_parking_vision/test/test_line_extract.py - line_extract 단위 시험 (바닥·선 색과 관계없이 대비로 검출)

역할: test_line_slot 의 합성 영상 (칸 옆 200 mm, 차선을 따라) 을 바닥·선 색만 바꿔 그려 대비 기준 검출을 확인한다.
      - 흰 바닥 + 파란 선 / 흰 바닥 + 검은 선 / 검은 바닥 + 흰 선 / 회색 바닥 + 노란 선 / 짙은 초록 바닥 + 흰 선:
        차선 쪽 선 (-0.14) 과 연석 선 (-0.26) 을 거리 3 mm, 각도 1 deg 안으로 찾음
      - 색 방식 (mode color, 이전) 은 흰 바닥 + 파란 선만 찾고 검은 / 흰 선은 하나도 못 찾음
      - 바닥의 검은 사각형 110 x 120 mm (핑키 차체 정도의 넓은 덩어리, 시야 안) 는 필터 폭 (30 mm) 보다 넓어 선이 아님.
      - polarity auto: 밝은 바닥 = dark, 어두운 바닥 = bright
      - 검은 판 + 흰 선에서 판 밖 (연석 선 바깥) 이 밝은 방 바닥이고 로봇이 칸 쪽으로 45 deg 돌아 시야 대부분이
        판 밖이어도 극성은 로봇 앞 주행 경로 기준이라 bright 로 유지, 흰 선을 찾음
      - 같은 판 (가장자리 -0.32) 을 직진 / 칸 쪽 10, 20 deg / 옆 -40 mm 자세로 봐도 판 가장자리는 선이 아님
        (시야에 잘린 판 밖 쐐기 끝, 비스듬한 가장자리의 계단 칸). step 0 (이전) 이면 10 deg 에서 가장자리가 잡힘
실행: cd ~/pinky_wall_parking && python3 -m pytest -q src/pinky_wall_parking_vision/test/test_line_extract.py
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math                                                                         # 각도

# --- 외부 라이브러리 ---------------------------------------------------------------
import cv2                                                                          # 회색조
import numpy as np                                                                  # 배열
import test_line_slot                                                               # 장면 선 (바꿔 그리기)
from test_line_slot import CAM                                                      # 카메라 모델 (같은 폴더)
from test_line_slot import render                                                   # 합성 영상 (같은 폴더)

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_vision.line_extract import detect                           # 시험 대상
from pinky_wall_parking_vision.line_extract import ExtractParams                    # 대비 / 색
from pinky_wall_parking_vision.line_extract import polarity_of                      # 극성
from pinky_wall_parking_vision.line_slot import LineParams                          # 검출 파라미터
from pinky_wall_parking_vision.line_slot import top_view                            # 역투영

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


def off_board(rgb, pose, edge, bright=200):
    """Return rgb with the ground beyond y < edge (world, off the board) painted bright."""
    v, u = np.mgrid[0:480, 0:640]
    g, ok = CAM.ground(u.ravel().astype(float), v.ravel().astype(float))
    c, s = math.cos(pose[2]), math.sin(pose[2])
    out = (ok & (pose[1] + s * g[:, 0] + c * g[:, 1] < edge)).reshape(480, 640)
    rgb = rgb.copy()
    rgb[out] = bright
    return rgb


def board_ys(lines, pose):
    """Return the board y (m) of found lines parallel to the board x axis (within 2 deg)."""
    c, s, ys = math.cos(pose[2]), math.sin(pose[2]), []
    for th, d, _, _ in lines:
        if abs(math.sin(th + pose[2])) < math.sin(math.radians(2)):
            px, py = -math.sin(th) * d, math.cos(th) * d                            # 선 위 한 점 (로봇 좌표)
            ys.append(pose[1] + s * px + c * py)
    return ys


def test_polarity_from_robot_path():
    pose = (0.3, -0.05, -math.radians(45))                                          # 칸 쪽으로 돈 자세
    rgb = off_board(render(pose, line=np.array(WHITE), floor=np.array(BLACK)), pose, -0.28)
    gray = top_view(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), CAM, LineParams())
    seen = top_view(np.full((480, 640), 255, np.uint8), CAM, LineParams()) > 0
    xp = ExtractParams()
    assert polarity_of(float(np.median(gray[seen])), xp) == "dark"                  # 시야 전체 중간값이면 뒤집힘
    ys = board_ys(detect(rgb, xp=xp)[1], pose)
    for want in (-0.14, -0.26):                                                     # 흰 차선 쪽 선, 연석 선
        assert min((abs(y - want) for y in ys), default=1.0) < 0.003, (want, ys)


def test_board_edge_is_not_a_line():
    def edge_found(pose, xp):
        rgb = off_board(render(pose, line=np.array(WHITE), floor=np.array(BLACK)), pose, -0.32)
        return any(abs(y + 0.32) < 0.010 for y in board_ys(detect(rgb, xp=xp)[1], pose))
    turned = (0.1, 0.0, -math.radians(10))
    for pose in ((0.1, 0.0, 0.0), turned, (0.1, 0.0, -math.radians(20)), (0.1, -0.04, 0.0)):
        assert not edge_found(pose, ExtractParams()), pose
    assert edge_found(turned, ExtractParams(step=0))                                # 경계 응답을 안 버리면 잡힘
