"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/ros_helpers.py - 노드 공용 작은 도구 (자세 곱, 스캔 점, 경로 메시지)

역할: 주차 노드들이 함께 쓰는 변환. 자세 a o b 와 그 역, 메시지 시각의 odom (기록 보간), 라이다 장착 자세 (tf),
      LaserScan -> odom 점, 기어 목록 -> nav_msgs/Path, 속도 명령, 칸 탐색의 건너뛴 후보 로그 문장, 영상 -> rgb,
      Ctrl+C 를 놓치지 않는 spin (시뮬 시간이 멈춰도 period 마다 깨어남, 무시된 SIGINT 복구).
실행: 라이브러리 (slot_parallel_node 에서 호출).
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math                                                                         # 삼각 함수
import signal                                                                       # SIGINT 처리기

# --- ROS 2, 외부 라이브러리 -------------------------------------------------------
from cv_bridge import CvBridgeError                                                 # 영상 형식 오류
from geometry_msgs.msg import PoseStamped                                           # 경로 점
from geometry_msgs.msg import Twist                                                 # 속도 명령
from nav_msgs.msg import Path                                                       # 경로
import numpy as np                                                                  # 점 배열
import rclpy                                                                        # spin
from rclpy.executors import ExternalShutdownException                               # launch 종료 (SIGINT 처리 후)
from rclpy.time import Time                                                         # tf 최신


def compose(a, b):
    """Return pose a o b, each (x, y, yaw)."""
    c, s = math.cos(a[2]), math.sin(a[2])                                           # a 방향
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]


def relative(a, b):
    """Return pose b (x, y, yaw) seen from pose a: the inverse of compose, so a o result = b."""
    dx, dy, c, s = b[0] - a[0], b[1] - a[1], math.cos(a[2]), math.sin(a[2])
    return (c * dx + s * dy, -s * dx + c * dy, b[2] - a[2])


def stamp(msg):
    """Return the header time of msg in seconds."""
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def pose_at(hist, t, latest):
    """Return the pose (x, y, yaw) at time t from hist rows (time, x, y, yaw), latest if t is before the history.

    A sensor message arrives late (camera over Wi-Fi: seconds), so its pose is the one at its own time stamp.
    """
    h = np.array(hist, dtype=float).reshape(-1, 4)
    if len(h) < 2 or t < h[0, 0]:                                                   # 기록 없음 / 기록보다 오래됨
        return latest
    return tuple(float(np.interp(t, h[:, 0], col)) for col in (h[:, 1], h[:, 2], np.unwrap(h[:, 3])))


def lidar_mount(buf, frame, yaw_offset_deg):
    """Return the lidar pose (x, y, yaw) in base_footprint from tf plus the mount yaw correction, or None if unknown."""
    if not buf.can_transform("base_footprint", frame, Time()):
        return None
    t = buf.lookup_transform("base_footprint", frame, Time()).transform
    q = t.rotation
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return t.translation.x, t.translation.y, yaw + math.radians(yaw_offset_deg)


def scan_points(msg, sensor, near=None):
    """Return valid scan points (Nx2) in the frame where the lidar is at sensor (x, y, yaw).

    near: real lidar near-range table (cut, [(range, bias), ...]) as line_extraction.REAL_NEAR, None = off.
    """
    r = np.asarray(msg.ranges, dtype=float)                                         # 거리
    a = sensor[2] + msg.angle_min + msg.angle_increment * np.arange(len(r))         # 방향 각
    ok = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)               # 유효 점
    if near is not None:                                                            # line_extraction 과 같은 보정
        cut, table = near
        ok &= r >= cut                                                              # 너무 가까운 값 버림
        r_tab, d_tab = np.array(table).T
        r = r - np.interp(r, r_tab, d_tab, left=d_tab[0], right=0.0)
    return np.column_stack([sensor[0] + r[ok] * np.cos(a[ok]), sensor[1] + r[ok] * np.sin(a[ok])])


def spin(node, period=0.1):
    """Spin until Ctrl+C or shutdown, waking every period s (wall clock) so Ctrl+C is seen even if sim time stops.

    rclpy.spin waits inside C until a callback is ready; with sim-time timers and a stopped /clock nothing
    becomes ready and KeyboardInterrupt (SignalHandlerOptions.NO) is never raised.
    A process started with & from a non-interactive shell inherits SIGINT ignored, and Python then installs
    no KeyboardInterrupt handler, so it is installed here explicitly.
    Shutdown from outside (rclpy's own signal handler, launch stop) raises ExternalShutdownException: also normal.
    """
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=period)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


def skip_text(best, n_cands, diag, n_lines, cars):
    """Return the search log text when no candidate can be used for confirmation (slot_search_node)."""
    what = (f"best ({best.cx:.3f}, {best.cy:.3f}) {best.src['check']}, {n_cands} cands" if best
            else "no candidate (" + " ".join(f"{k} {v}" for k, v in diag.items()) + ")")
    pucks = ", ".join(f"({c[0]:.3f}, {c[1]:.3f})" for c in cars)
    return f"skip: {what} | lines {n_lines} | cars [{pucks}]"


def to_rgb(bridge, msg, compressed, logger):
    """Return the rgb8 image of msg (CompressedImage if compressed), or None with a warning on a bad image."""
    try:
        return bridge.compressed_imgmsg_to_cv2(msg, "rgb8") if compressed else bridge.imgmsg_to_cv2(msg, "rgb8")
    except CvBridgeError as exc:                                                    # 한 장 오류로 멈추지 않게
        logger.warn(f"image: {exc}")
        return None


def twist(v, w):
    """Return a geometry_msgs/Twist with linear x v and angular z w."""
    msg = Twist()
    msg.linear.x, msg.angular.z = float(v), float(w)
    return msg


def path_msg(gears, frame_id, stamp):
    """Return a nav_msgs/Path of all gear points."""
    path = Path()
    path.header.frame_id, path.header.stamp = frame_id, stamp
    for x, y, yaw in (q for pts, _ in gears for q in pts):
        pose = PoseStamped(header=path.header)
        pose.pose.position.x, pose.pose.position.y = float(x), float(y)
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        path.poses.append(pose)
    return path
