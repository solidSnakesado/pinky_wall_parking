"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/slot_search_node.py - 칸 위치 모르는 상태에서 평행 칸 찾기 (ROS 2 노드)

역할: 차선을 따라 저속 직진하며 카메라 칸 선 지도 (line_map) 와 라이다 앞뒤 차 (원통) 를 쌓고, slot_fusion 으로 빈 칸을
      확정하면 정지해서 주차 노드 (slot_parallel_node) 에 넘긴다.
- 구독 : 영상 (image_topic, compressed = true 면 CompressedImage, reliable depth 1), odom, scan, tf
- 발행 : cmd_vel, slot_search/state (String), slot_search/debug (String JSON, 영상 처리마다 + 상태 바뀔 때 판단 근거,
         search_record 참고. 학습 데이터용으로 bag 에 녹화), 칸 넘기기 = slot_goal.GoalSender (slot_parallel/goal + goal_size (잰 칸
         길이·폭) + goal_cars (탐색 중 본 이웃 차) + goal_occ (칸 둘레 물체 격자, 모양 무관), 같은 header). 서비스: slot_search/start
방법: CRUISE: cruise_v 전진, 조향 = lane_keep (선 기준 주행, 선을 보기 전에는 출발 방향 유지), 영상은 image_period 마다 한 장
        - 자세: 출발 기준 (출발 = 원점, 진행 = +x. 실물 odom 은 누적되어 그대로 쓰면 선 지도 범위 밖), goal 만 odom.
          영상·스캔은 찍힌 시각 (header stamp) 의 odom (기록 약 20 s 보간): 영상이 늦게 오면 구분선이 지도에서 흩어짐
        - 라이다: 스캔 -> LidarView (원통 = 이웃 차 중심, 모든 점 격자 = 물체가 있는 곳, 모양 무관 -> 찬 칸은 후보에서 뺌)
        - 카메라: LineMap.add (영상, 자세, 이웃 차 상자 + 라이다가 본 물체 자리) -> 지도 선 -> fuse -> 첫 후보가 need 출처 (기본 cam+lidar) 이고
          최근 confirm_k 개 후보가 모두 평균에서 confirm_tol 안이면 확정
      STOP: 정지, settle 초 (기본 0 = 바로) 뒤 confirm_k 개 평균을 goal 로 -> DONE. 줄 끝 (row_end) / max_dist 면 정지 + FAIL
      pick: 0 = 가장 좋은 후보 (기본), n >= 1 = 진행 방향으로 n 번째 빈 칸 (앞의 빈 칸이 먼저 보여야 셀 수 있음)
      slot_side 는 주차 노드와 같아야 함 (반대쪽 후보는 확정에 안 씀). slot_length = 표준 칸 길이. min_scans = 영상 전 스캔 수
      size_free = true 면 표준 칸 크기 없이 카메라로 잰 네 변만으로 칸을 찾음 (slot_fusion.FusionParams 하한·상한).
      이때 본 나눔 선·연석 폭을 DividerMemory 로 기억 (지도에서 사라져도 씀, 칸 여러 개 간격은 나눔)
실행: ros2 run pinky_wall_parking_maneuver slot_search_node 뒤 ros2 service call /slot_search/start std_srvs/srv/Trigger
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
from collections import deque                                                       # odom 기록
import math                                                                         # 각도

# --- ROS 2, 외부 라이브러리 -------------------------------------------------------
from cv_bridge import CvBridge                                                      # 영상 변환
from geometry_msgs.msg import Twist                                                 # 속도 명령
from nav_msgs.msg import Odometry                                                   # odom
import numpy as np                                                                  # 평균
from pinky_wall_parking_perception.line_extraction import REAL_NEAR                 # 실물 근거리 보정표
from pinky_wall_parking_vision.line_map import LineMap                              # 칸 선 지도
import rclpy                                                                        # ROS 2 파이썬
from rclpy.node import Node                                                         # 노드 기본 클래스
from rclpy.qos import qos_profile_sensor_data                                       # 센서 QoS
from rclpy.qos import QoSProfile                                                    # 영상 QoS
from rclpy.qos import ReliabilityPolicy                                             # 영상 QoS
from sensor_msgs.msg import CompressedImage                                         # 압축 영상
from sensor_msgs.msg import Image                                                   # 원본 영상
from sensor_msgs.msg import LaserScan                                               # 라이다
from std_msgs.msg import String                                                     # 상태
from std_srvs.srv import Trigger                                                    # 시작
from tf2_ros import Buffer                                                          # tf 버퍼
from tf2_ros import TransformListener                                               # tf 수신

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.lane_keep import LaneKeep                          # 선 기준 주행
from pinky_wall_parking_maneuver.obstacles import body_half                         # 차체 치수
from pinky_wall_parking_maneuver.obstacles import ObsParams                         # 원통·차체 파라미터
from pinky_wall_parking_maneuver.occupancy import LidarView                         # 원통 + 물체 있는 곳 누적
from pinky_wall_parking_maneuver.ros_helpers import compose                         # 자세 곱
from pinky_wall_parking_maneuver.ros_helpers import lidar_mount                     # 라이다 장착 자세
from pinky_wall_parking_maneuver.ros_helpers import pose_at                         # 찍힌 시각의 odom
from pinky_wall_parking_maneuver.ros_helpers import relative                        # 출발 기준 자세
from pinky_wall_parking_maneuver.ros_helpers import scan_points                     # 스캔 -> 점
from pinky_wall_parking_maneuver.ros_helpers import skip_text                       # 확정에 못 쓰는 후보 로그
from pinky_wall_parking_maneuver.ros_helpers import spin                            # Ctrl+C, launch 종료 처리 spin
from pinky_wall_parking_maneuver.ros_helpers import stamp                           # 메시지 시각
from pinky_wall_parking_maneuver.ros_helpers import to_rgb                          # 영상 -> rgb
from pinky_wall_parking_maneuver.ros_helpers import twist                           # 속도 메시지
from pinky_wall_parking_maneuver.row_end import row_end                             # 줄 끝 판정
from pinky_wall_parking_maneuver.search_record import record                        # 판단 근거 기록
from pinky_wall_parking_maneuver.search_record import to_json                       # 기록 -> JSON
from pinky_wall_parking_maneuver.slot_fusion import DividerMemory                   # 본 나눔 선 기억 (size_free)
from pinky_wall_parking_maneuver.slot_fusion import fuse                            # 칸 융합
from pinky_wall_parking_maneuver.slot_fusion import FusionParams                    # 칸 규격
from pinky_wall_parking_maneuver.slot_fusion import pick_along                      # n 번째 빈 칸
from pinky_wall_parking_maneuver.slot_goal import GoalSender                        # 주차 노드로 넘기기
from pinky_wall_parking_maneuver.t_parking_node import yaw_of                       # 쿼터니언 -> yaw


class SlotSearchNode(Node):

    def __init__(self):
        super().__init__("slot_search")
        self.p = p = {n: self.declare_parameter(n, v).value for n, v in (
            ("image_topic", "camera/image_raw"), ("compressed", False), ("image_period", 0.2),
            ("cruise_v", 0.03), ("k_yaw", 1.5), ("max_dist", 0.6), ("need", "cam+lidar"),
            ("confirm_k", 6), ("confirm_tol", 0.005), ("slot_side", 1), ("settle", 0.0), ("min_scans", 3),
            ("laser_yaw_offset_deg", 0.0), ("near_correction", False), ("slot_length", 0.230), ("camera_file", ""),
            ("pick", 0), ("size_free", False))}
        self.op, self.bridge = ObsParams(), CvBridge()
        self.fp = FusionParams(length=p["slot_length"], size_free=bool(p["size_free"]))  # 칸 규격 / 잰 크기만
        self.phase, self.odom, self.lidar, self.start = "IDLE", None, None, None    # 상태, odom, 라이다 tf, 출발
        self.map, self.track, self.hits, self.img_t = None, None, [], -1e9          # 지도, 원통, 연속 후보, 영상 시각
        self.dbg_t, self.scans, self.hist = -1e9, 0, deque(maxlen=600)              # 진단 로그 시각, 스캔 수, odom 기록
        self.buf = Buffer()                                                         # tf (라이다 장착 위치)
        self.tfl = TransformListener(self.buf, self)
        self.cmd_pub   = self.create_publisher(Twist, "cmd_vel", 10)
        self.sender    = GoalSender(self)                                           # 칸 goal + 잰 크기 + 이웃 차
        self.state_pub = self.create_publisher(String, "slot_search/state", 10)
        self.dbg_pub   = self.create_publisher(String, "slot_search/debug", 50)        # 판단 근거 (학습 데이터)
        self.cmd, self.last, self.end = (0.0, 0.0), {}, None                       # 마지막 속도, 마지막 판단, 줄 끝
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(CompressedImage if p["compressed"] else Image, p["image_topic"], self.on_image,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))  # best-effort 는 거의 잃음
        self.create_service(Trigger, "slot_search/start", self.on_start)
        self.create_timer(0.05, self.on_timer)                                      # 20 Hz
        self.get_logger().info(f"slot_search ready: image {p['image_topic']} (compressed {p['compressed']}), cruise "
                               f"{p['cruise_v']} m/s, max {p['max_dist']} m, need {p['need']}, "
                               f"confirm {p['confirm_k']} x {p['confirm_tol'] * 1000:.0f} mm, "
                               f"size {'measured only' if p['size_free'] else 'standard'}")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def set_phase(self, phase, **extra):
        self.phase = phase
        self.state_pub.publish(String(data=phase))
        self.get_logger().info(f"slot search {phase}")
        self.publish_record(phase, **extra)

    def publish_record(self, event, img=None, lines=(), **extra):
        """Publish the current search record (search_record.record) on slot_search/debug."""
        if self.odom is None or self.start is None:
            return
        cars = self.track.pucks() if self.track is not None else []
        occ = len(self.track.occupied()) if self.track is not None else 0
        rec = record(self.now(), event, self.phase, relative(self.start, self.odom), self.cmd, img=img, lines=lines,
                     cars=cars, occ=occ, fp=self.fp, end=self.end, **{**self.last, **extra})
        self.dbg_pub.publish(String(data=to_json(rec)))

    def on_odom(self, msg):
        self.odom = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_of(msg.pose.pose.orientation))
        self.hist.append((stamp(msg), *self.odom))                                  # 약 20 s (30 Hz)

    def on_start(self, request, response):
        if self.odom is None or self.phase == "CRUISE":
            response.success, response.message = False, f"busy or no odom ({self.phase})"
            return response
        self.start, self.track, self.hits, self.scans, self.end = self.odom, LidarView(self.op), [], 0, None
        self.last = {}
        self.map = LineMap.with_camera(self.p["camera_file"], self.p["confirm_tol"])  # 한 줄 <= confirm_tol 인 바닥만
        self.keep = LaneKeep(self.p["cruise_v"], self.p["k_yaw"], self.fp)          # 선 기준 주행 (새 선)
        self.mem = DividerMemory(self.fp) if self.fp.size_free else None            # 본 나눔 선·폭 (새 탐색)
        self.set_phase("CRUISE")
        response.success, response.message = True, "started"
        return response

    def on_scan(self, msg):
        if self.odom is None or self.phase != "CRUISE":
            return
        self.lidar = self.lidar or lidar_mount(self.buf, msg.header.frame_id, self.p["laser_yaw_offset_deg"])
        if self.lidar is None:
            return
        sensor = compose(relative(self.start, pose_at(self.hist, stamp(msg), self.odom)), self.lidar)
        self.track.update(scan_points(msg, sensor, REAL_NEAR if self.p["near_correction"] else None), sensor[:2])
        self.scans += 1

    def on_image(self, msg):
        if (self.phase != "CRUISE" or self.odom is None or self.scans < self.p["min_scans"]
                or self.now() - self.img_t < self.p["image_period"]):
            return
        self.img_t, odom = self.now(), relative(self.start, pose_at(self.hist, stamp(msg), self.odom))
        if (rgb := to_rgb(self.bridge, msg, self.p["compressed"], self.get_logger())) is None:
            return
        (hl, hw, _), cars = body_half(self.op), self.track.pucks()                  # 차체 반치수, 이웃 차 중심 (출발 기준)
        boxes = [(*relative(odom, (*c, 0.0))[:2], 0.0, hl, hw) for c in cars]       # 로봇 기준 상자 (방향 = 진행 방향)
        self.map.add(rgb, odom, boxes + self.track.occluders(odom))                 # + 라이다가 본 물체와 그 뒤 (가림)
        lines, diag = self.map.lines(), {}
        if self.keep.update(lines, odom):                                           # 처음 고른 차선 쪽 선
            self.get_logger().info(self.keep.text(odom))
        if self.mem is not None:
            self.mem.update(lines, odom)
        self.check(fuse(lines, cars, odom, self.fp, diag=diag, occ=self.track.occupied(), mem=self.mem),
                   len(lines), cars, diag)
        self.end = row_end(lines, odom, self.fp, self.map)                          # 줄 끝, 빈 칸 없음 (타이머가 멈춤)
        self.publish_record("image", img=stamp(msg), lines=lines)                   # 이 영상의 판단 근거

    def check(self, cands, n_lines, cars, diag):
        diag["wrong_side"] = sum(c.side != self.p["slot_side"] for c in cands)     # 반대편 (차로 쪽) 후보 수
        cands = [c for c in cands if c.side == self.p["slot_side"]]                 # 반대편 칸은 확정에 안 씀
        best = cands[0] if cands else None
        if self.p["pick"] > 0:                                                      # 진행 방향으로 n 번째 빈 칸
            best = pick_along(cands, self.p["pick"], self.p["need"])
        self.last = {"cands": cands, "wrong_side": diag["wrong_side"], "best": best, "diag": dict(diag),
                     "hits": len(self.hits), "spread": None}                       # 기록용 (확정에 못 쓰는 경우)
        if best is None or best.src["check"] != self.p["need"]:
            if self.now() - self.dbg_t >= 1.0:                                      # 진단: 확정에 못 쓰는 경우 (1 초 1 번)
                self.dbg_t = self.now()
                self.get_logger().info(skip_text(best, len(cands), diag, n_lines, cars))
            return
        self.hits = (self.hits + [best])[-self.p["confirm_k"]:]                     # 최근 confirm_k 개
        mx, my = np.mean([h.cx for h in self.hits]), np.mean([h.cy for h in self.hits])
        spread = max(math.hypot(h.cx - mx, h.cy - my) for h in self.hits)           # 평균에서 가장 먼 후보
        self.last.update(hits=len(self.hits), spread=spread)
        self.get_logger().info(f"candidate ({best.cx:.3f}, {best.cy:.3f}) {best.src} "
                               f"[{len(self.hits)}, spread {spread * 1000:.1f} mm]")
        if len(self.hits) >= self.p["confirm_k"] and spread <= self.p["confirm_tol"] and self.phase == "CRUISE":
            self.stop_t = self.now()
            self.set_phase("STOP")

    def on_timer(self):
        if self.phase == "CRUISE":
            if self.end or math.hypot(self.odom[0] - self.start[0], self.odom[1] - self.start[1]) > self.p["max_dist"]:
                self.cmd = (0.0, 0.0)
                self.cmd_pub.publish(twist(0.0, 0.0))
                self.end = self.end or f"max_dist {self.p['max_dist']} m: no slot confirmed"
                self.get_logger().info(self.end)
                return self.set_phase("FAIL")
            w = self.keep.turn(relative(self.start, self.odom))                     # 선 기준 (선 전: 출발 방향 유지)
            self.cmd = (self.p["cruise_v"], w)
            self.cmd_pub.publish(twist(*self.cmd))
        elif self.phase == "STOP":
            self.cmd = (0.0, 0.0)
            self.cmd_pub.publish(twist(0.0, 0.0))
            if self.now() - self.stop_t >= self.p["settle"]:                        # 바로 넘김 (멈춤 대기는 주차 노드 settle)
                self.handoff()

    def handoff(self):
        h = self.hits
        cx, cy = float(np.mean([s.cx for s in h])), float(np.mean([s.cy for s in h]))
        yaw = math.atan2(np.mean([math.sin(s.yaw) for s in h]), np.mean([math.cos(s.yaw) for s in h]))
        rel, (cx, cy, yaw) = (cx, cy), compose(self.start, (cx, cy, yaw))           # 출발 기준 -> odom
        size = (float(np.mean([s.length for s in h])), float(np.mean([s.width for s in h])))
        cars = [compose(self.start, (*c, 0.0))[:2] for c in self.track.pucks()]     # 탐색 중 본 이웃 차 (odom)
        near = 2.0 * size[0] + 0.05                                                 # 칸 둘레 (앞뒤 이웃 칸 + 여유)
        occ = [compose(self.start, (float(x), float(y), 0.0))[:2] for x, y in self.track.occupied()
               if math.hypot(x - rel[0], y - rel[1]) <= near]                       # 모양 무관 물체 격자 (odom)
        self.sender.send((cx, cy, yaw), size, cars, self.get_clock().now().to_msg(), occ)
        self.get_logger().info(f"goal slot ({cx:.3f}, {cy:.3f}, {math.degrees(yaw):.1f} deg, side {h[-1].side}), "
                               f"from start ({rel[0]:.3f}, {rel[1]:.3f}), length {size[0]:.3f}, "
                               f"width {size[1]:.3f}, cars {len(cars)}, occ {len(occ)}, {h[-1].src}")
        self.set_phase("DONE", goal={"start": [round(rel[0], 4), round(rel[1], 4)], "odom": [round(cx, 4),
                       round(cy, 4), round(yaw, 4)], "length": round(size[0], 4), "width": round(size[1], 4)})


def main(args=None):
    rclpy.init(args=args)
    node = SlotSearchNode()
    try:
        spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
