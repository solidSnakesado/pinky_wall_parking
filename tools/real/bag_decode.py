"""tools/real/bag_decode.py - bag 메시지 풀기와 bag 한 개 읽기 (ROS 없이)

역할: bag 도구 (bag_video, search_eval, line_check, odom_drift) 가 함께 쓰는 읽기. CDR 바이트 -> 값 (dec_*: LaserScan,
      Odometry, String, Path, PoseStamped, Vector3Stamped, PoseArray, CompressedImage, Twist, TFMessage),
      bag 폴더 -> 토픽별 시각 순서 목록 (load), 라이다 장착 자세 (mount, /tf_static), 시각 t 의 값 (latest, odom_at).
      자세 곱은 패키지의 pose_math (ROS 없는 파일, 빌드 없이 저장소 경로로 import).
실행: 라이브러리.
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import glob                                                                         # mcap 파일 찾기
import math                                                                         # 각도
import os                                                                           # 경로
import sys                                                                          # 패키지 경로

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np                                                                  # 배열

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../src/pinky_wall_parking_maneuver")]  # 도구 폴더, 패키지 (빌드 없이)
from bag_read import Cdr                                                            # noqa: E402  CDR 읽개
from bag_read import read_mcap                                                      # noqa: E402  MCAP 읽기
from pinky_wall_parking_maneuver.pose_math import compose                           # noqa: E402  자세 곱


def yaw(q):
    qx, qy, qz, qw = q
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def dec_string(d):
    return Cdr(d).string()


def dec_odom(d):
    c = Cdr(d)
    t, _ = c.header()
    c.string()                                                                      # child_frame_id
    p = c.pose()
    return t, p[0], p[1], yaw(p[3:])


def dec_scan(d):
    c = Cdr(d)
    t, frame = c.header()
    a0, _, da, _, _, rmin, rmax = c.get("7f", 4)
    n = c.get("I", 4)[0]
    r = np.frombuffer(c.d, "<f4", n, c.o)
    return t, frame, a0, da, rmin, rmax, r


def dec_pose_stamped(d):
    c = Cdr(d)
    t, _ = c.header()
    p = c.pose()
    return t, (p[0], p[1], yaw(p[3:]))


def dec_path(d):
    c = Cdr(d)
    c.header()
    pts = []
    for _ in range(c.get("I", 4)[0]):
        c.header()
        p = c.pose()
        pts.append((p[0], p[1], yaw(p[3:7])))
    return pts


def dec_vec3_stamped(d):
    c = Cdr(d)
    t, _ = c.header()
    return t, c.get("3d", 8)


def dec_pose_array(d):
    c = Cdr(d)
    t, _ = c.header()
    pts = []
    for _ in range(c.get("I", 4)[0]):
        p = c.pose()
        pts.append((p[0], p[1]))
    return t, pts


def dec_image(d):
    c = Cdr(d)
    t, _ = c.header()
    c.string()                                                                      # format
    n = c.get("I", 4)[0]
    return t, c.d[c.o:c.o + n]


def dec_twist(d):
    c = Cdr(d)
    v = c.get("6d", 8)
    return v[0], v[5]


def dec_tf(d):
    """Return [(parent, child, (x, y, yaw))] of a TFMessage."""
    c, out = Cdr(d), []
    for _ in range(c.get("I", 4)[0]):
        _, parent = c.header()
        child = c.string()
        p = c.pose()
        out.append((parent, child, (p[0], p[1], yaw(p[3:]))))
    return out


def mount(tf_static, frame, base="base_footprint"):
    """Return the 2D pose of frame in base from static transforms (identity if unknown)."""
    parent = {child: (par, p) for par, child, p in tf_static}
    chain, f = [], frame
    while f != base and f in parent and len(chain) < 20:
        chain.append(parent[f][1])
        f = parent[f][0]
    pose = (0.0, 0.0, 0.0)
    for p in reversed(chain):
        pose = compose(pose, p)
    return pose


TOPICS = {"/odom", "/scan", "/camera/image_raw/compressed", "/cmd_vel", "/tf_static", "/slot_search/state",
          "/slot_parallel/state", "/slot_parallel/path", "/slot_parallel/goal", "/slot_parallel/goal_size",
          "/slot_parallel/goal_occ"}


def load(bag_dir):
    files = sorted(glob.glob(os.path.join(bag_dir, "*.mcap")))
    if not files:
        raise SystemExit(f"mcap 없음: {bag_dir}")
    msgs = [m for f in files for m in read_mcap(f, TOPICS)]
    msgs.sort(key=lambda m: m[1])
    ev = {k: [] for k in ("odom", "scan", "img", "cmd", "search", "park", "path", "goal", "size", "occ")}
    tf_static = []
    for topic, t, d in msgs:
        if topic == "/odom":
            ev["odom"].append(dec_odom(d))
        elif topic == "/scan":
            ev["scan"].append((t, dec_scan(d)))
        elif topic == "/camera/image_raw/compressed":
            ev["img"].append((t, d))                                                # 풀기는 쓸 때만
        elif topic == "/cmd_vel":
            ev["cmd"].append((t, dec_twist(d)))
        elif topic == "/tf_static":
            tf_static += dec_tf(d)
        elif topic == "/slot_search/state":
            ev["search"].append((t, dec_string(d)))
        elif topic == "/slot_parallel/state":
            ev["park"].append((t, dec_string(d)))
        elif topic == "/slot_parallel/path":
            ev["path"].append((t, dec_path(d)))
        elif topic == "/slot_parallel/goal":
            ev["goal"].append((t, dec_pose_stamped(d)[1]))
        elif topic == "/slot_parallel/goal_size":
            ev["size"].append((t, dec_vec3_stamped(d)[1]))
        elif topic == "/slot_parallel/goal_occ":
            ev["occ"].append((t, dec_pose_array(d)[1]))
    if not ev["odom"]:
        raise SystemExit("odom 없음: 영상을 만들 수 없음")
    return ev, tf_static


def latest(seq, t):
    """Return the value of the last (time, value) at or before t, or None."""
    lo, hi = 0, len(seq)
    while lo < hi:
        mid = (lo + hi) // 2
        if seq[mid][0] <= t:
            lo = mid + 1
        else:
            hi = mid
    return (seq[lo - 1][1], seq[lo - 1][0]) if lo else (None, None)


def odom_at(od, t):
    i = int(np.clip(np.searchsorted(od[:, 0], t), 1, len(od) - 1))
    a, b = od[i - 1], od[i]
    f = 0.0 if b[0] == a[0] else float(np.clip((t - a[0]) / (b[0] - a[0]), 0.0, 1.0))
    return a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3])
