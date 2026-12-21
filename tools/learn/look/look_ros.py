"""tools/learn/look/look_ros.py - 모델 노드 (look_pick_node.py) 의 ROS 메시지 풀기

역할: 시각 (stamp), 영상 화소 (pixels, cv_bridge 없이 = venv 의 NumPy 2 와 안 부딪힘; 핑키 압축 영상도),
      라이다 장착 자세 (mount, tf + 로봇별 yaw 보정), 로봇 값 (robot: 실물 launch 와 같은 ROBOTS 표, 12-21).
실행: 라이브러리 (look_pick_node.py)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import ast  # launch 파일의 ROBOTS 표 읽기 (launch 를 띄우지 않고)
import math  # 도 -> 라디안
import os  # 경로

# --- ROS 2, 외부 라이브러리 -------------------------------------------------------
import cv2  # 압축 영상 풀기
import numpy as np  # 배열
from pinky_wall_parking_maneuver.pose_math import yaw_of  # 쿼터니언 -> yaw


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def mount(buf, frame, yaw_deg=0.0):
    """Return the lidar pose (x, y, yaw) in base_footprint from tf plus the mount yaw
    correction (deg), or None (as ros_helpers.lidar_mount, which pulls in cv_bridge
    built for NumPy 1).
    """
    from rclpy.time import Time  # tf 최신 (여기서: 시험은 ROS 없이 이 파일을 읽음)

    if not buf.can_transform('base_footprint', frame, Time()):
        return None
    t = buf.lookup_transform('base_footprint', frame, Time()).transform
    return t.translation.x, t.translation.y, yaw_of(t.rotation) + math.radians(yaw_deg)


def robot(repo, name):
    """Return (lidar yaw correction deg, camera file path) of a real robot from the
    ROBOTS table of slot_parallel_real.launch.py (the one table lot_real also reads).
    """
    launch = 'src/pinky_wall_parking_maneuver/launch/slot_parallel_real.launch.py'
    with open(os.path.join(repo, launch)) as f:
        tree = ast.parse(f.read())
    table = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'ROBOTS'
    )
    if name not in table:
        raise ValueError(f'robot must be one of {sorted(table)}: {name}')
    yaw, cam = table[name]
    return yaw, os.path.join(repo, 'src/pinky_wall_parking_vision/config', cam)


def pixels(msg):
    """Return a raw Image (or a CompressedImage: bgr8) as an (h, w, ch) array and its
    encoding (mono8, rgb8, bgr8).
    """
    if hasattr(msg, 'format'):  # sensor_msgs/CompressedImage (핑키 camera_ros)
        return cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR), 'bgr8'
    ch = 1 if msg.encoding == 'mono8' else 3
    pix = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    return pix[:, : msg.width * ch].reshape(msg.height, msg.width, ch), msg.encoding
