"""src/pinky_wall_parking_maneuver/launch/slot_parallel_real.launch.py - 실물 라인 평행 칸 주차 실행 (PC)

실행 구성 (PC. 핑키 쪽 bringup_robot.launch.xml 과 camera_ros 카메라 노드는 따로 실행):
  1. slot_search_node: 칸 위치 모름 -> 차선 따라 직진, 카메라 칸 선 (압축 영상, 로봇별 카메라 파일) + 라이다 앞뒤 차로
     칸 확정 -> slot_parallel/goal. 시작은 /slot_search/start
  2. slot_parallel_node: goal 을 받아 정지 관측 -> 칸 경로 계획 -> 차량식 추종 -> 마무리 정렬
     (search_only:=true 면 띄우지 않음: 탐색만 하고 멈춤, 선 검출 시험용)
- 시뮬 launch (slot_parallel_sim) 와 같은 칸 규격·판 범위 계산. 차이: 시뮬·평가·republish 없음, use_sim_time false,
  영상 = 핑키 camera/image_raw/compressed, 라이다 = 핑키 /scan, 로봇별 값 (ROBOTS) = 라이다 장착 각도·근거리 보정·카메라 파일
- 판 범위 (bounds) = 장면 YAML (기본 실물 판과 같은 scene_line_parallel_230_real_board.yaml) 의 board, 출발 (odom 원점) 기준
- start_y: 출발 y (장면 좌표, 기본 -0.160 = 판 (90, 260), 차선 쪽 선까지 110 mm), start_yaw: 출발 방향 (deg, 비우면 0)
- slot_x / slot_y: 칸 중심 (장면 좌표). 탐색으로 goal 을 받으면 쓰지 않음 (/slot_parallel/start 로 칸을 아는 주차만 씀)
인자: robot (ROBOTS 키), scene, slot_length, style, entry_gear, slot_x, slot_y, start_y, start_yaw, keep_lines,
      tol_x, line_margin, search_only
실행: ros2 launch pinky_wall_parking_maneuver slot_parallel_real.launch.py search_only:=true
      ros2 launch pinky_wall_parking_maneuver slot_parallel_real.launch.py style:=multi entry_gear:=1 keep_lines:=true
      ros2 service call /slot_search/start std_srvs/srv/Trigger
주의: 핑키에는 명령 끊김 정지가 없음 (무선이 끊기면 마지막 속도로 계속 감). 손으로 멈출 준비
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math                                                                         # 출발 방향 회전
import os                                                                           # 경로 결합

# --- ROS 2 launch ------------------------------------------------------------------
from ament_index_python.packages import get_package_share_directory                 # 패키지 설치 경로
from launch import LaunchDescription                                                # 실행 구성
from launch.actions import DeclareLaunchArgument                                    # 인자
from launch.actions import OpaqueFunction                                           # 인자 값으로 구성
from launch.substitutions import LaunchConfiguration                                # 인자 값 읽기
from launch_ros.actions import Node                                                 # 노드 실행
import yaml                                                                         # 장면 판 범위

ROBOTS    = {"pinky1": (-2.2, "camera_pinky1.yaml")}                                # 로봇 -> (라이다 yaw 보정 deg, 카메라 파일)
NODE_ARGS = [("robot", "pinky1"), ("scene", "scene_line_parallel_230_real_board.yaml"), ("slot_length", "0.230"),
             ("style", "multi"), ("entry_gear", "1"), ("slot_x", "0.360"), ("slot_y", "-0.330"),
             ("start_y", "-0.160"), ("start_yaw", ""), ("keep_lines", "true"), ("tol_x", ""),
             ("line_margin", ""), ("search_only", "false")]                         # 노드 / 장면 인자


def setup(context):
    arg = {n: LaunchConfiguration(n).perform(context) for n, _ in NODE_ARGS}        # 인자 값
    if arg["robot"] not in ROBOTS:                                                  # 오타를 launch 시작 때 알림
        raise ValueError(f"robot must be one of {sorted(ROBOTS)}: {arg['robot']}")
    yaw_off, cam_file = ROBOTS[arg["robot"]]
    sim_share = get_package_share_directory("pinky_wall_parking_sim")
    cam_path  = os.path.join(get_package_share_directory("pinky_wall_parking_vision"), "config", cam_file)
    dy        = float(arg["start_y"] or 0.0)                                        # 출발 y (장면 좌표)
    yaw       = math.radians(float(arg["start_yaw"] or 0.0))                        # 출발 방향 (장면 좌표)
    c, s      = math.cos(yaw), math.sin(yaw)

    def to_start(x, y):                                                             # 장면 좌표 -> 출발 (odom) 기준
        return c * x + s * (y - dy), -s * x + c * (y - dy)
    sx, sy    = to_start(float(arg["slot_x"]), float(arg["slot_y"]))
    scene     = yaml.safe_load(open(os.path.join(sim_share, "config", arg["scene"])))
    bx, by    = (scene.get("board") or {}).get("x", (-0.40, 1.40)), (scene.get("board") or {}).get("y", (-0.32, 0.50))
    board     = [to_start(x, y) for x in bx for y in by]                            # 판 네 모서리
    lidar     = {"laser_yaw_offset_deg": yaw_off, "near_correction": True}          # 실물 라이다 보정
    params    = {"use_sim_time": False, "slot_x": sx, "slot_y": sy,
                 "slot_yaw_deg": -math.degrees(yaw), "slot_side": 1, "length": float(arg["slot_length"]),
                 "style": arg["style"], "entry_gear": int(arg["entry_gear"]),
                 "keep_lines": arg["keep_lines"].lower() == "true", **lidar,
                 "bounds": [min(p[0] for p in board), max(p[0] for p in board),     # 판 범위 -> 출발 기준
                            min(p[1] for p in board), max(p[1] for p in board)],
                 **({"tol_x": float(arg["tol_x"])} if arg["tol_x"] else {}),
                 **({"line_margin": float(arg["line_margin"])} if arg["line_margin"] else {})}  # 비우면 SlotParams 기본
    nodes = [Node(package="pinky_wall_parking_maneuver", executable="slot_search_node", name="slot_search",
                  output="screen",
                  parameters=[{"use_sim_time": False, "slot_side": 1, **lidar, "compressed": True,
                               "image_topic": "camera/image_raw/compressed", "camera_file": cam_path,
                               "slot_length": float(arg["slot_length"])}])]
    if arg["search_only"].lower() != "true":                                        # 주차 노드 (goal 을 받으면 주차)
        nodes.append(Node(package="pinky_wall_parking_maneuver", executable="slot_parallel_node",
                          name="slot_parallel", output="screen", parameters=[params]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value) for name, value in NODE_ARGS],
        OpaqueFunction(function=setup),
    ])
