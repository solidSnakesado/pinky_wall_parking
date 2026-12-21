"""tools/learn/look/test_look_ros.py - 모델 노드의 메시지 풀기·로봇 값 시험 (ROS 없이, 12-21 실물 연결)

역할: - robot: 실물 launch 와 같은 ROBOTS 표에서 pinky1 의 라이다 yaw 보정 (-2.2 도) 과 있는 카메라 파일을
        읽고, 없는 로봇은 오류
      - pixels: 핑키 압축 영상 (CompressedImage 꼴) 을 bgr8 로, 원본 영상 (mono8) 은 그대로 푼다
실행: cd ~/pinky_wall_parking && python3 -m pytest -q tools/learn/look/test_look_ros.py
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import os  # 파일 있음
from types import SimpleNamespace  # 가짜 메시지

# --- 외부 라이브러리 ---------------------------------------------------------------
import cv2  # 압축
import numpy as np  # 배열
import pytest  # 오류 확인
from look_ros import pixels, robot  # 시험 대상
from look_scene import REPO  # 저장소 폴더


def test_the_robot_values_come_from_the_real_launch_table():
    yaw, cam = robot(REPO, 'pinky1')
    assert yaw == -2.2 and os.path.isfile(cam) and cam.endswith('camera_pinky1.yaml')
    with pytest.raises(ValueError, match='pinky1'):
        robot(REPO, 'pinky9')


def test_compressed_and_raw_images_decode_to_the_same_pixels():
    img = np.zeros((48, 64, 3), np.uint8)
    img[10:20, 5:30] = (40, 120, 220)
    ok, png = cv2.imencode('.png', img)  # 손실 없는 압축 (값 비교)
    msg = SimpleNamespace(format='png', data=png.tobytes())
    pix, enc = pixels(msg)
    assert ok and enc == 'bgr8' and np.array_equal(pix, img)
    mono = img[:, :, 0]
    raw = SimpleNamespace(
        encoding='mono8', height=48, width=64, step=64, data=mono.tobytes()
    )
    pix, enc = pixels(raw)
    assert enc == 'mono8' and np.array_equal(pix[:, :, 0], mono)
