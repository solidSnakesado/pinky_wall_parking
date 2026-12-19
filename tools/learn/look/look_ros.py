"""tools/learn/look/look_ros.py - 모델 노드 (look_pick_node.py) 의 ROS 메시지 풀기

역할: 시각 (stamp), 영상 화소 (pixels, cv_bridge 없이 = venv 의 NumPy 2 와 안 부딪힘),
      라이다 장착 자세 (mount, tf).
실행: 라이브러리 (look_pick_node.py)
"""

# --- ROS 2, 외부 라이브러리 -------------------------------------------------------
import numpy as np  # 배열
from pinky_wall_parking_maneuver.pose_math import yaw_of  # 쿼터니언 -> yaw
from rclpy.time import Time  # tf 최신


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def mount(buf, frame):
    """Return the lidar pose (x, y, yaw) in base_footprint from tf, or None (as
    ros_helpers.lidar_mount, which pulls in cv_bridge built for NumPy 1).
    """
    if not buf.can_transform('base_footprint', frame, Time()):
        return None
    t = buf.lookup_transform('base_footprint', frame, Time()).transform
    return t.translation.x, t.translation.y, yaw_of(t.rotation)


def pixels(msg):
    """Return a raw Image as an (h, w, ch) array and its encoding (mono8, rgb8)."""
    ch = 1 if msg.encoding == 'mono8' else 3
    pix = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    return pix[:, : msg.width * ch].reshape(msg.height, msg.width, ch), msg.encoding
