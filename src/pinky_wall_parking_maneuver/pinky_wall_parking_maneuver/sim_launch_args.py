"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/sim_launch_args.py

시뮬 주차 launch 인자 표

역할: slot_parallel_sim.launch.py (lot_sim 도 포함) 의 인자 기본값 (SIM_ARGS, NODE_ARGS) 과 라이다·구동
      모델 짝 (LIDARS, DRIVES). (slot_parallel_sim.launch.py 에서 나눔, 파일 200 줄 규칙)
"""

SIM_ARGS = [
    ('use_gpu', 'true'),
    ('viewer', 'true'),
    ('camera', 'false'),
    ('physics_config', ''),
    ('lidar_model', 'ideal'),  # 시뮬로 넘기는 인자
    ('drive_model', 'ideal'),
    ('parked', ''),
    ('rtf', '1.0'),
]


LIDARS = {
    'ideal': ('/scan', 0.0, False),  # 시뮬 모델 -> (스캔, yaw, 근거리)
    'real_c1': ('/scan_real', -2.2, True),
}  # 짝을 launch 에서 고정


DRIVES = {
    'ideal': 'cmd_vel',
    'real_pinky1': '/cmd_vel_cmd',
}  # 시뮬 모델 -> 노드 명령 토픽


NODE_ARGS = [
    ('scene', 'scene_line_parallel.yaml'),
    ('slot_length', '0.170'),
    ('slot_width', '0.120'),
    ('style', 'multi'),
    ('entry_gear', '-1'),
    ('slot_x', '0.600'),
    ('slot_y', '-0.200'),
    ('start_y', ''),
    ('start_yaw', ''),
    ('keep_lines', 'false'),
    ('tol_x', ''),
    ('eval', 'false'),
    ('search', 'false'),
    ('line_margin', ''),
    ('compressed', 'false'),
    ('pick', '0'),
    ('max_dist', ''),
    ('cruise_v', ''),
    ('start_x', ''),
    ('size_free', 'false'),
    ('slot_yaw', ''),
    ('slot_open_ends', '0'),
]  # 노드 / 장면 인자
