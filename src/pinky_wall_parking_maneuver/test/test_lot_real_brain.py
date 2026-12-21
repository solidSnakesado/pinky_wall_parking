"""src/pinky_wall_parking_maneuver/test/test_lot_real_brain.py

실물 주차장 launch 의 brain 스위치 시험 (ROS 없이, 12-21 실물 모델 주행)

확인: brain 을 끄면 lot_drive 는 brain False (예전과 같음), center 와 같이 켜면 brain True 이고 노드 목록은
      같음 (모델 노드는 제어 PC 에서 따로 띄움), center 없이 켜면 launch 시작 때 오류 (모델은 가운데 주행의
      줄 고르기만 함)
실행: python3 -m pytest src/pinky_wall_parking_maneuver/test/test_lot_real_brain.py
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import pytest  # 오류 확인

# --- 시험 대상 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.lot_real_args import real_nodes
from test_lot_real_args import ARG, CAM, LOT, YAW  # 기본 인자, 지도

ON = {'rows': 'N,PAR,P,M', 'entry_back': '0.4', 'arrows': 'fix', 'center': 'true'}


def test_the_brain_switch_reaches_the_drive_only():
    old, drive = real_nodes(LOT, {**ARG, **ON}, CAM, YAW)
    new, brain = real_nodes(LOT, {**ARG, **ON, 'brain': 'true'}, CAM, YAW)
    assert drive['brain'] is False and brain['brain'] is True
    assert old == new and {**drive, 'brain': True} == brain


def test_the_brain_without_the_center_drive_fails_at_launch():
    with pytest.raises(ValueError, match='center'):
        real_nodes(LOT, {**ARG, **ON, 'center': 'false', 'brain': 'true'}, CAM, YAW)
