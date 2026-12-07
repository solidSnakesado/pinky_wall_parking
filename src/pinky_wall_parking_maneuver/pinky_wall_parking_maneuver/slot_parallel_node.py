"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/slot_parallel_node.py - 라인 평행 칸 주차 (ROS 2 노드)

역할: 라이다로 앞뒤 이웃 (핑키 원통 또는 모양 무관 물체) 을 찾고 평행 칸 경로 (slot_parallel) 를 만들어 차량식으로 따라가 주차한다.
- 구독: odom, scan, tf, 탐색이 넘긴 칸 (slot_goal.GoalInbox: goal, goal_size, goal_cars, goal_occ). 발행:
  cmd_vel, slot_parallel/state, slot_parallel/path. 서비스: slot_parallel/start (Trigger)
방법: OBSERVE (정지, 퍼크 -> 이웃 핑키 OBB, 물체 격자 -> 물체 상자) -> PLAN -> DRIVE -> ALIGN -> DONE. 탐색이 이웃 차를 넘기면 OBSERVE 생략, PLAN 은
      칸 안 경로부터 (settle 과 겹침). DRIVE 의 앞보기보다 짧은 기어와 ALIGN 은 방향 추종 (fine). 안전 정지 = self_filter
      (odom 끊김, 차체에 닿는 스캔 점, 들린 앞판이 가리면 PAUSE 뒤 재개). 칸 = 파라미터 (실험) 또는 goal (탐색 칸, 크기 = 같은 시각 goal_size)
실행: slot_parallel_sim.launch.py / slot_parallel_real.launch.py (탐색과 함께), 실험은 /slot_parallel/start 호출
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
from dataclasses import replace                                                     # 파라미터 일부 바꾸기
import math                                                                         # 삼각 함수
import threading                                                                    # 계획 스레드
import time                                                                         # 멈춤 대기

# --- ROS 2, 외부 라이브러리 -------------------------------------------------------
from geometry_msgs.msg import Twist                                                 # 속도 명령
from nav_msgs.msg import Odometry                                                   # odom
from nav_msgs.msg import Path                                                       # 경로 표시
from pinky_wall_parking_perception.line_extraction import REAL_NEAR                 # 실물 근거리 보정표
import rclpy                                                                        # ROS 2 파이썬
from rclpy.node import Node                                                         # 노드 기본 클래스
from rclpy.qos import qos_profile_sensor_data                                       # 센서 QoS
from rclpy.signals import SignalHandlerOptions                                      # Ctrl+C 직접 처리
from sensor_msgs.msg import LaserScan                                               # 라이다
from std_msgs.msg import String                                                     # 상태
from std_srvs.srv import Trigger                                                    # 시작 요청
from tf2_ros import Buffer                                                          # tf 버퍼
from tf2_ros import TransformListener                                               # tf 수신

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.car_path import CarParams                          # 차량 파라미터
from pinky_wall_parking_maneuver.car_path import PathFollower                       # 경로 추종
from pinky_wall_parking_maneuver.obstacles import ObsParams                         # 장애물 파라미터
from pinky_wall_parking_maneuver.obstacles import PuckTrack                         # 퍼크 누적
from pinky_wall_parking_maneuver.obstacles import split_scan                        # 퍼크 / 나머지
from pinky_wall_parking_maneuver.occupancy import LidarView                         # 물체 격자 (모양 무관)
from pinky_wall_parking_maneuver.ros_helpers import compose                         # 자세 곱
from pinky_wall_parking_maneuver.ros_helpers import lidar_mount                     # 라이다 장착 자세
from pinky_wall_parking_maneuver.ros_helpers import path_msg                        # 경로 메시지
from pinky_wall_parking_maneuver.ros_helpers import scan_points                     # 스캔 점
from pinky_wall_parking_maneuver.ros_helpers import spin                            # Ctrl+C 처리 spin
from pinky_wall_parking_maneuver.ros_helpers import twist                           # 속도 명령
from pinky_wall_parking_maneuver.self_filter import SelfFilter                      # 안전 정지 (자기 몸 제외)
from pinky_wall_parking_maneuver.slot_goal import GoalInbox                         # 탐색이 넘긴 칸 정보
from pinky_wall_parking_maneuver.slot_parallel import line_intrusion                # 칸 선 침범 깊이
from pinky_wall_parking_maneuver.slot_parallel import neighbor_boxes                # 이웃 상자 (핑키 / 물체)
from pinky_wall_parking_maneuver.slot_parallel import plan_align                    # 마무리 정렬
from pinky_wall_parking_maneuver.slot_parallel import plan_area                     # 칸 밖 계획 범위
from pinky_wall_parking_maneuver.slot_parallel import plan_inside                   # 칸 안 경로 (먼저 계산)
from pinky_wall_parking_maneuver.slot_parallel import plan_slot_parallel            # 칸 경로
from pinky_wall_parking_maneuver.slot_parallel import Slot                          # 칸
from pinky_wall_parking_maneuver.slot_parallel import SlotParams                    # 칸 파라미터
from pinky_wall_parking_maneuver.t_parking_node import declare                      # dataclass 파라미터
from pinky_wall_parking_maneuver.t_parking_node import yaw_of                       # 쿼터니언 -> yaw


class SlotParallelNode(Node):

    def __init__(self):
        super().__init__("slot_parallel")
        self.cp, self.sp0, self.op = declare(self, CarParams), declare(self, SlotParams), ObsParams()
        self.sp, self.goal_t, self.inbox = self.sp0, None, GoalInbox(self, self.on_goal)
        self.p = p = {n: self.declare_parameter(n, v).value for n, v in (
            ("slot_x", 0.600), ("slot_y", -0.200), ("slot_yaw_deg", 0.0), ("slot_side", 1), ("observe_time", 2.0),
            ("assoc", 0.08), ("stop_margin", 0.003), ("odom_timeout", 0.5), ("max_align", 3), ("settle", 0.5),
            ("laser_yaw_offset_deg", 0.0), ("near_correction", False), ("align_yaw_len", 0.02))}
        self.slot, self.phase = Slot(p["slot_x"], p["slot_y"], math.radians(p["slot_yaw_deg"]), p["slot_side"]), "IDLE"
        self.odom, self.odom_t, self.pts, self.lidar = None, 0.0, None, None        # 최신 odom, 닿을 수 있는 점, 라이다 tf
        self.track, self.t0, self.gears, self.follow = None, 0.0, None, None        # 퍼크, 관측 시작, 경로, 추종
        self.view = None                                                            # 관측 중 물체 격자 (odom)
        self.nbs, self.aligns, self.intr = [], 0, 0.0                               # 이웃 상자, 정렬 횟수, 침범 (m)
        self.fine = replace(self.cp, goal_tol=0.001, yaw_len=p["align_yaw_len"])    # 짧은 경로: 방향 추종, 끝 1 mm
        self.guard = SelfFilter(self.op, p["stop_margin"], REAL_NEAR if p["near_correction"] else None)
        self.buf = Buffer()                                                         # tf (라이다 장착 자세)
        self.tfl = TransformListener(self.buf, self)
        self.cmd_pub   = self.create_publisher(Twist, "cmd_vel", 10)
        self.state_pub = self.create_publisher(String, "slot_parallel/state", 10)
        self.path_pub  = self.create_publisher(Path, "slot_parallel/path", 10)
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
        self.create_service(Trigger, "slot_parallel/start", self.on_start)
        self.create_timer(0.05, self.on_timer)                                      # 20 Hz
        self.get_logger().info(f"slot_parallel ready: style {self.sp.style}, entry {self.sp.entry_gear}, "
                               f"keep_lines {self.sp.keep_lines}, laser yaw {p['laser_yaw_offset_deg']} deg")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_odom(self, msg):
        q = msg.pose.pose
        self.odom, self.odom_t = (q.position.x, q.position.y, yaw_of(q.orientation)), self.now()

    def on_scan(self, msg):
        if self.odom is None:
            return
        self.lidar = self.lidar or lidar_mount(self.buf, msg.header.frame_id, self.p["laser_yaw_offset_deg"])
        if self.lidar is None:
            return
        self.pts = self.guard.update(msg, self.lidar, self.odom, self.now())        # 닿을 수 있는 점 (odom, 자기 몸 제외)
        if self.phase == "OBSERVE":                                                 # 스캔 점 (odom) -> 퍼크
            sensor = compose(self.odom, self.lidar)                                 # 라이다 odom 자세
            pts = scan_points(msg, sensor, REAL_NEAR if self.p["near_correction"] else None)
            self.track.update(split_scan(pts, sensor[:2], self.op)[0])
            self.view.update(pts, sensor[:2])                                       # 모양 무관 물체 격자

    def on_start(self, request, response, goal_t=None):
        if self.odom is None or self.phase in ("OBSERVE", "PLAN", "DRIVE", "ALIGN"):
            response.success, response.message = False, f"busy or no odom ({self.phase})"
            return response
        self.track, self.t0, self.aligns, self.intr, self.guard.paused = PuckTrack(self.op), self.now(), 0, 0.0, None
        self.view = LidarView(self.op)
        self.sp, self.goal_t = self.sp0, goal_t                                     # goal 시각 (없음 = 실험 칸)
        self.set_phase("OBSERVE")
        response.success, response.message = True, "started"
        return response

    def on_goal(self, pose, t):
        self.slot = Slot(*pose, self.slot.side)                                     # 칸 중심·방향 (odom)
        res = self.on_start(None, Trigger.Response(), t)                            # 크기·이웃 차는 같은 시각의 inbox
        self.get_logger().info(f"goal ({pose[0]:.3f}, {pose[1]:.3f}, {math.degrees(pose[2]):.1f} deg): {res.message}")

    def plan(self, pucks, occ):
        nbs, notes = neighbor_boxes(pucks, self.slot, self.sp, self.op, self.p["assoc"], occ)  # 앞뒤 이웃 칸 상자
        t, why = self.now(), {}                                                     # 계획 시작, 실패 이유
        self.nbs, inside = nbs, plan_inside(self.slot, nbs, self.op, self.sp)       # 칸 안: 출발 자세와 무관 (멈추는 동안)
        time.sleep(max(0.0, self.p["settle"] - (self.now() - self.t0)))             # 다 멈춘 자세에서 칸 밖 계획
        start, t_in = self.odom, self.now() - t                                     # 출발 자세, 칸 안 + 멈춤 대기 시간
        self.gears = plan_slot_parallel(start, self.slot, nbs, plan_area(start, self.slot, self.sp), self.cp, self.op,
                                        self.sp, why=why, inside=inside)
        ok, n = ("ok" if self.gears else f"failed ({why['reason']})"), len(self.gears or [])
        self.get_logger().info(f"plan {ok} in {self.now() - t:.1f} s (in-slot + settle {t_in:.1f} s), gears {n}, "
                               f"slot {self.sp.length:.3f} x {self.sp.width:.3f} m | " + "; ".join(notes))
        self.set_phase("READY" if self.gears else "FAIL")

    def on_timer(self):
        if self.phase in ("OBSERVE", "PLAN", "DRIVE", "ALIGN") and self.now() - self.odom_t > self.p["odom_timeout"]:
            return self.stop("STOP odom timeout")
        box = self.inbox                                                            # 탐색이 넘긴 크기·이웃 차
        got = box.cars.get(self.goal_t) if self.goal_t in box.sizes else None       # 둘 다 왔으면 관측 생략
        if self.phase == "OBSERVE" and (got is not None or self.now() - self.t0 >= self.p["observe_time"]):
            if self.goal_t is not None:                                             # 탐색 칸 = 탐색이 잰 크기
                if self.goal_t not in box.sizes:
                    return self.stop("FAIL no slot size")
                self.sp = replace(self.sp0, **dict(zip(("length", "width"), box.sizes[self.goal_t])))
            self.set_phase("PLAN")
            pucks = self.track.pucks() if got is None else got                     # 원통 (이웃 핑키)
            occ = box.occ.get(self.goal_t, []) if got is not None else self.view.occupied().tolist()  # 물체 격자
            threading.Thread(target=self.plan, args=(pucks, occ), daemon=True).start()
        elif self.phase == "PLAN":
            self.cmd_pub.publish(Twist())                                           # 계획 중 정지
        elif self.phase == "READY":
            self.follow = PathFollower(self.gears, self.cp, self.fine)              # 짧은 기어 = ALIGN 과 같은 추종
            self.set_phase("DRIVE")
        elif self.phase in ("DRIVE", "ALIGN"):
            kind, say = self.guard.verdict(self.odom, self.pts, self.now())         # go / wait / stop, 바뀔 때 알릴 말
            if kind == "stop":
                return self.stop(say)                                               # 차체에 닿는 점 / 기다리는 동안 움직임
            if say:                                                                 # 일시 정지 알림 (상태 토픽) / 재개 (단계 다시 알림)
                self.get_logger().warn(say + " - check the front panel, resumes when clear" * (kind == "wait"))
                self.state_pub.publish(String(data=say)) if kind == "wait" else self.set_phase(self.phase)
            if kind == "wait":                                                      # 자기 부품이 라이다를 가림 -> 풀릴 때까지 정지
                return self.cmd_pub.publish(Twist())
            self.intr = max(self.intr, line_intrusion(self.odom, self.slot, self.sp, self.op))
            self.cmd_pub.publish(twist(*self.follow.step(self.odom)))
            if self.follow.done:
                self.finish_drive()

    def finish_drive(self):
        x, y, a = self.slot.to_slot(self.odom)                                      # 칸 좌표 base 자세
        x += (self.op.body_x[0] + self.op.body_x[1]) / 2                            # 차체 중심 (근사)
        self.get_logger().info(f"{self.phase} end (odom): x {x * 1000:+.1f} y {y * 1000:+.1f} mm, "
                               f"yaw {math.degrees(a):+.2f} deg, line intrusion {self.intr * 1000:.1f} mm")
        fix = plan_align(self.odom, self.slot, self.nbs, self.cp, self.op, self.sp)
        if not fix or self.aligns >= self.p["max_align"]:
            return self.stop("DONE" if fix == [] else f"FAIL {'align limit' if fix else 'align not found'}")
        self.aligns, self.gears = self.aligns + 1, fix
        self.follow = PathFollower(fix, self.fine)                                  # 방향 추종 (짧은 경로)
        self.set_phase("ALIGN")

    def set_phase(self, phase):
        if phase in ("DRIVE", "ALIGN"):                                             # 따라갈 경로 표시
            self.path_pub.publish(path_msg(self.gears, "odom", self.get_clock().now().to_msg()))
        self.phase = phase
        self.state_pub.publish(String(data=phase))
        self.get_logger().info(f"slot parallel {phase}")

    def stop(self, reason):
        self.halt(), self.set_phase(reason)

    def halt(self):
        for _ in range(10):
            self.cmd_pub.publish(Twist())


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)           # Ctrl+C 뒤에도 발행 가능
    node = SlotParallelNode()
    try:
        spin(node)                                                                  # Ctrl+C 를 0.1 s 안에 받음
    finally:
        node.halt()                                                                 # Ctrl+C 에도 정지 명령
        node.destroy_node()
        rclpy.try_shutdown()
