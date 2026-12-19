"""src/pinky_wall_parking_maneuver/test/test_lot_sim_lead.py

시뮬 launch 평행 탐색 시작 거리

역할: lot_sim_args.drive_params 의 lead_min 이 실물 launch (lot_real_args) 와 같은 계산 = 탐색 노드 카메라로
      나눔 선을 믿는 거리 (ArrowEye.far) 인지 확인 (12-18 try6: 빠져 0 이라 평행 B 를 못 봄).
실행: cd ~/pinky_wall_parking && python3 -m pytest -q \
      src/pinky_wall_parking_maneuver/test/test_lot_sim_lead.py
"""

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.lot_sim_args import drive_params  # 시험 대상
from pinky_wall_parking_maneuver.search_params import DEFAULTS  # 카메라 파일
from pinky_wall_parking_vision.arrow_find import ArrowEye  # 믿을 거리

ARG = dict.fromkeys(('park_type', 'slot'), 'front')
ARG.update(lead_max='0.3', entry_back='0.4', arrows='fix')
ARG.update(center='true', brain='true')


def test_the_sim_lead_is_the_camera_sure_range_as_on_the_real_robot():
    p = drive_params(ARG, 'map.yaml', {}, 0.0, False)
    far = ArrowEye(DEFAULTS['camera_file'], DEFAULTS['confirm_tol']).far
    assert p['lead_min'] == far and 0.2 < far < 0.6
