"""src/pinky_wall_parking_maneuver/launch/slot_parallel_sim.launch.py - 시뮬 라인 평행 칸 주차 실행

실행 구성:
  1. 시뮬 (pinky_wall_parking_sim/scene_sim.launch.py): scene (기본 scene_line_parallel.yaml = 170 mm 칸,
     scene_line_parallel_230.yaml = 230 mm 칸. 칸 3 개, 앞뒤 칸에 핑키)
  2. slot_parallel_node: 정지 관측 (라이다 퍼크 -> 이웃 OBB) -> 칸 경로 계획 -> 차량식 추종 -> 마무리 정렬
  3. (search:=true) slot_search_node: 칸 위치 모름 -> 차선 따라 직진, 카메라 칸 선 + 라이다 앞뒤 차로 칸 확정
     -> slot_parallel/goal -> 2 가 바로 주차. 카메라 켬 (camera true, physics_config 비우면 mujoco_real_camera.yaml).
     2 의 slot_x / slot_y 는 이때 평가 (eval) 의 정답 칸으로만 쓰임
- 모두 use_sim_time (시뮬 /clock). 칸 위치 = 장면의 가운데 칸 (장면 좌표 (slot_x, slot_y), 0 deg, 차선 = 칸 왼쪽)
- 칸 밖 계획 범위 = 주차 노드가 칸 기준으로 정함 (slot_parallel.plan_area, 판 크기 안 씀)
- start_y: 로봇 출발 y (장면 좌표, 비우면 0 = 장면 YAML 의 start). 노드에는 출발 (odom 원점) 기준으로 바꿔
  slot_y - start_y 를 넘김 (두 라인 장면 모두 YAML start = 원점)
- start_yaw: 로봇 출발 방향 (deg, 장면 좌표, + = 왼쪽, 비우면 0). 노드에는 출발 기준 칸 자세 (위치를 -start_yaw 회전,
  slot_yaw_deg = -start_yaw) 를 넘김
인자: scene (config 파일 이름), slot_length / slot_width (장면의 칸 길이·폭 m = 선 가운데 간격. 폭 기본 0.120 = 라인 장면 모두),
      style (multi / video), entry_gear (-1 후진 / +1 전진 진입), slot_x, slot_y,
      start_x (로봇 출발 x m, 장면 좌표, 비우면 0), start_y, start_yaw, keep_lines (true = 칸 선 넘지 않기),
      use_gpu, viewer, camera, physics_config, rtf (배속, 기본 1 = 실시간. 2 = 시뮬 2 배 빠르게, scene_sim 참고),
      lidar_model (ideal = /scan 그대로 / real_c1 = 실물 특성 /scan_real + 노드 laser yaw -2.2°, 근거리 보정),
      parked (세워 둘 핑키: 비우면 장면 그대로 / none / 장면 parked 의 번호 "0,2"),
      pick (0 = 가장 좋은 후보 / n = 진행 방향으로 n 번째 빈 칸), max_dist (탐색 거리 한도 m, 비우면 노드 기본),
      cruise_v (탐색 직진 속도 m/s, 비우면 노드 기본 0.03),
      drive_model (ideal = 명령이 바로 반영 / real_pinky1 = 실물 반응 지연, 노드 명령은 /cmd_vel_cmd 로 나감),
      tol_x (정렬 허용 길이 방향 m, 비우면 SlotParams 기본),
      eval (true = slot_parallel_eval: MuJoCo 정답 위치로 최종 자세·칸 선 침범·이웃 거리·odom 오차 요약),
      search (true = slot_search_node 로 칸 찾기, 시작은 /slot_search/start),
      line_margin (keep_lines 칸 선 여유 m, 비우면 SlotParams 기본 0),
      compressed (true = 영상을 JPEG 압축 영상 camera/image_raw/compressed 로 다시 발행 (image_transport republish,
        실물과 같은 토픽) 하고 탐색 노드가 그것을 받음, search 일 때만)
      size_free (true = 탐색 노드가 표준 칸 크기 없이 카메라로 잰 변 + 본 나눔 선 기억으로 칸 찾기, 기본 false),
      slot_yaw (평가 정답 칸의 진행 방향, 장면 좌표 deg, 비우면 0. 출발이 -x 쪽인 주차장 (lot_sim) 은 180)
실행: ros2 launch pinky_wall_parking_maneuver slot_parallel_sim.launch.py entry_gear:=-1
      ros2 launch pinky_wall_parking_maneuver slot_parallel_sim.launch.py scene:=scene_line_parallel_230.yaml \
          slot_length:=0.230 style:=video
      ros2 launch pinky_wall_parking_maneuver slot_parallel_sim.launch.py scene:=scene_line_parallel_230.yaml \
          slot_length:=0.230 style:=video entry_gear:=1 start_y:=-0.040
      ros2 launch pinky_wall_parking_maneuver slot_parallel_sim.launch.py scene:=scene_line_parallel_230.yaml \
          slot_length:=0.230 style:=multi entry_gear:=1 keep_lines:=true
      ros2 launch pinky_wall_parking_maneuver slot_parallel_sim.launch.py scene:=scene_line_parallel_230.yaml \
          slot_length:=0.230 style:=multi entry_gear:=1 keep_lines:=true lidar_model:=real_c1
      ros2 service call /slot_parallel/start std_srvs/srv/Trigger
      ros2 launch pinky_wall_parking_maneuver slot_parallel_sim.launch.py scene:=scene_line_parallel_230.yaml \
          slot_length:=0.230 style:=multi entry_gear:=1 keep_lines:=true lidar_model:=real_c1 search:=true eval:=true
      ros2 service call /slot_search/start std_srvs/srv/Trigger
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math                                                                         # 출발 방향 회전
import os                                                                           # 경로 결합

# --- ROS 2 launch ------------------------------------------------------------------
from ament_index_python.packages import get_package_share_directory                 # 패키지 설치 경로
from launch import LaunchDescription                                                # 실행 구성
from launch.actions import DeclareLaunchArgument                                    # 인자
from launch.actions import IncludeLaunchDescription                                 # 다른 launch 포함
from launch.actions import OpaqueFunction                                           # 인자 값으로 구성
from launch.launch_description_sources import PythonLaunchDescriptionSource         # .launch.py 읽기
from launch.substitutions import LaunchConfiguration                                # 인자 값 읽기
from launch_ros.actions import Node                                                 # 노드 실행

SIM_ARGS  = [("use_gpu", "true"), ("viewer", "true"), ("camera", "false"),
             ("physics_config", ""), ("lidar_model", "ideal"),                      # 시뮬로 넘기는 인자
             ("drive_model", "ideal"), ("parked", ""), ("rtf", "1.0")]
LIDARS    = {"ideal": ("/scan", 0.0, False),                                        # 시뮬 모델 -> (스캔, yaw, 근거리)
             "real_c1": ("/scan_real", -2.2, True)}                                 # 짝을 launch 에서 고정
DRIVES    = {"ideal": "cmd_vel", "real_pinky1": "/cmd_vel_cmd"}                     # 시뮬 모델 -> 노드 명령 토픽
NODE_ARGS = [("scene", "scene_line_parallel.yaml"), ("slot_length", "0.170"), ("slot_width", "0.120"),
             ("style", "multi"), ("entry_gear", "-1"), ("slot_x", "0.600"), ("slot_y", "-0.200"),
             ("start_y", ""), ("start_yaw", ""), ("keep_lines", "false"), ("tol_x", ""), ("eval", "false"),
             ("search", "false"), ("line_margin", ""), ("compressed", "false"),
             ("pick", "0"), ("max_dist", ""), ("cruise_v", ""), ("start_x", ""),
             ("size_free", "false"), ("slot_yaw", "")]                              # 노드 / 장면 인자


def setup(context):
    arg = {n: LaunchConfiguration(n).perform(context) for n, _ in NODE_ARGS}        # 인자 값
    sim_share = get_package_share_directory("pinky_wall_parking_sim")
    lidar     = LaunchConfiguration("lidar_model").perform(context)
    if lidar not in LIDARS:                                                         # 오타를 launch 시작 때 알림
        raise ValueError(f"lidar_model must be one of {sorted(LIDARS)}: {lidar}")
    scan, yaw_off, near = LIDARS[lidar]
    drive     = LaunchConfiguration("drive_model").perform(context)
    if drive not in DRIVES:
        raise ValueError(f"drive_model must be one of {sorted(DRIVES)}: {drive}")
    remaps    = [("scan", scan), ("cmd_vel", DRIVES[drive])]                        # 스캔, 속도 명령 토픽
    dx, dy    = float(arg["start_x"] or 0.0), float(arg["start_y"] or 0.0)          # 출발 위치 (장면 좌표)
    yaw       = math.radians(float(arg["start_yaw"] or 0.0))                        # 출발 방향 (장면 좌표)
    c, s      = math.cos(yaw), math.sin(yaw)

    def to_start(x, y):                                                             # 장면 좌표 -> 출발 (odom) 기준
        return c * (x - dx) + s * (y - dy), -s * (x - dx) + c * (y - dy)
    sx, sy    = to_start(float(arg["slot_x"]), float(arg["slot_y"]))
    sim_args  = {"scene": os.path.join(sim_share, "config", arg["scene"]), "start_x": arg["start_x"],
                 "start_y": arg["start_y"], "start_yaw": arg["start_yaw"],
                 **{n: LaunchConfiguration(n) for n, _ in SIM_ARGS}}
    search    = arg["search"].lower() == "true"
    if search:                                                                      # 칸 찾기 = 카메라 필요
        cfg = LaunchConfiguration("physics_config").perform(context)
        sim_args.update(camera="true", physics_config=cfg or "mujoco_real_camera.yaml")
    slot_yaw  = float(arg["slot_yaw"] or 0.0)                                       # 칸 방향 (장면 좌표 deg)
    params    = {"use_sim_time": True, "slot_x": sx, "slot_y": sy,
                 "slot_yaw_deg": slot_yaw - math.degrees(yaw), "slot_side": 1, "length": float(arg["slot_length"]),
                 "style": arg["style"], "entry_gear": int(arg["entry_gear"]),
                 "keep_lines": arg["keep_lines"].lower() == "true",
                 "laser_yaw_offset_deg": yaw_off, "near_correction": near,
                 **({"tol_x": float(arg["tol_x"])} if arg["tol_x"] else {}),
                 **({"line_margin": float(arg["line_margin"])} if arg["line_margin"] else {})}  # 비우면 SlotParams 기본
    ev = [Node(package="pinky_wall_parking_maneuver", executable="slot_parallel_eval", name="slot_parallel_eval",
               output="screen", parameters=[params])] if arg["eval"].lower() == "true" else []
    jpeg = search and arg["compressed"].lower() == "true"                           # 압축 영상으로 탐색
    ev += [Node(package="pinky_wall_parking_maneuver", executable="slot_search_node", name="slot_search",
                output="screen", remappings=remaps,
                parameters=[{"use_sim_time": True, "slot_side": 1, "laser_yaw_offset_deg": yaw_off,
                             "near_correction": near, "compressed": jpeg,
                             "image_topic": "camera/image_raw/compressed" if jpeg else "camera/image_raw",
                             "slot_length": float(arg["slot_length"]), "slot_width": float(arg["slot_width"]),
                             "pick": int(arg["pick"]),
                             "size_free": arg["size_free"].lower() == "true",
                             **({"max_dist": float(arg["max_dist"])} if arg["max_dist"] else {}),
                             **({"cruise_v": float(arg["cruise_v"])} if arg["cruise_v"] else {})}])] if search else []
    ev += [Node(package="image_transport", executable="republish", name="camera_compress",
                parameters=[{"in_transport": "raw", "out_transport": "compressed", "use_sim_time": True}],
                remappings=[("in", "camera/image_raw"),
                            ("out/compressed", "camera/image_raw/compressed")])] if jpeg else []
    return [*ev, IncludeLaunchDescription(PythonLaunchDescriptionSource(
                os.path.join(sim_share, "launch", "scene_sim.launch.py")), launch_arguments=sim_args.items()),
            Node(package="pinky_wall_parking_maneuver", executable="slot_parallel_node", name="slot_parallel",
                 output="screen", parameters=[params], remappings=remaps)]


def generate_launch_description():
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value) for name, value in SIM_ARGS + NODE_ARGS],
        OpaqueFunction(function=setup),
    ])
