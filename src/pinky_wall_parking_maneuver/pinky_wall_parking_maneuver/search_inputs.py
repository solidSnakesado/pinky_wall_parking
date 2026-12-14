"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/search_inputs.py

탐색 센서 입력 (odom, 스캔, 영상), 찍힌 시각 순서로 처리

역할: odom 기록 (on_odom), 스캔 -> 찍힌 시각 자세로 점 -> SearchCore.scan (가까운 물체면 정지), 영상 ->
      SearchCore.image (칸 확정이면 STOP; 영상 간격·찍힌 시각 자세·풀기 = shot, 직각 탐색의 확정 뒤
      다시 재기도 씀). (slot_search_node / perp_search_node 가 상속, 파일 200 줄 규칙)
방법: 영상 처리는 따로 된 실행 줄 (img_group, 노드는 run(threads=2)) 에서 돌아, 처리하는 동안에도 odom·스캔을
      빠짐없이 받는다 (한 줄이면 느린 PC 에서 odom 이 0.5 s 밀리고 스캔을 버림: 12-14 젯슨 실측).
      - 스캔은 waiting 에 모았다가 그 시각까지 odom 이 오면 오래된 것부터 처리 (feed). 영상은 lock 을
        잡고, 찍힌 시각 뒤의 odom 과 스캔이 올 때까지 기다린 뒤 (최대 image_period, wait_odom) 그 시각까지의
        스캔을 먼저 처리하고 (take) 그 시각 자세로 처리 = 재생 도구와 같은 찍힌 시각 순서
      - 영상 간격 image_period 는 찍힌 시각으로 잼 (처리 속도와 무관)
      - lock = 탐색 계산 (core) 을 바꾸는 동안 (영상·스캔 처리, 노드의 판단 주기는 unless_busy)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import threading  # 영상 줄과 센서 줄
from collections import deque  # odom 기록, 기다리는 스캔
from contextlib import contextmanager  # unless_busy

# --- ROS 2, 외부 라이브러리 -------------------------------------------------------
from pinky_wall_parking_perception.line_extraction import (
    REAL_NEAR,  # 실물 근거리 보정표
)
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup  # 영상 줄

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.pose_math import (
    compose,  # 자세 곱
    pose_at,  # 찍힌 시각의 odom
    relative,  # 출발 기준 자세
    scan_points,  # 스캔 -> 점
    stamp,  # 메시지 시각
    yaw_of,  # 쿼터니언 -> yaw
)
from pinky_wall_parking_maneuver.ros_helpers import (
    lidar_mount,  # 라이다 장착 자세
    to_rgb,  # 영상 -> rgb
)


class SearchInputs:
    """Sensor callbacks of the search, processed in stamp order (mixin for the search
    nodes, uses their attributes: p, phase, odom, start, core, lidar, buf, bridge).
    """

    def setup_inputs(self):
        """Make the odom record, the waiting scans, the lock and the image group."""
        self.hist = deque(maxlen=600)  # odom 기록 약 20 s (30 Hz)
        self.waiting = deque(maxlen=self.hist.maxlen)  # odom 을 기다리는 스캔
        self.lock, self.odom_cv = threading.Lock(), threading.Condition()
        self.img_group, self.img_t = MutuallyExclusiveCallbackGroup(), -1e9
        self.scan_t = -1e9  # 받은 마지막 스캔 시각

    def on_odom(self, msg):
        self.odom = (
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            yaw_of(msg.pose.pose.orientation),
        )
        self.hist.append((stamp(msg), *self.odom))
        with self.odom_cv:
            self.odom_cv.notify_all()  # 기다리는 영상
        self.feed()

    def on_scan(self, msg):
        self.scan_t = stamp(msg)
        with self.odom_cv:
            self.odom_cv.notify_all()  # 기다리는 영상
        if self.odom is None or self.phase != 'CRUISE':
            return
        self.waiting.append(msg)  # 한 토픽이라 찍힌 시각 순서
        self.feed()

    def feed(self):
        """Process the waiting scans that their odom has reached, unless the image line
        is busy (it takes them first, take).
        """
        if self.waiting and self.lock.acquire(blocking=False):
            try:
                self.take(self.hist[-1][0])
            finally:
                self.lock.release()

    def take(self, upto):
        """Process the waiting scans stamped at or before upto, oldest first (the
        caller holds the lock).
        """
        hist = tuple(self.hist)  # 다른 줄이 덧붙이는 중에도 그대로인 사본
        while self.waiting and stamp(self.waiting[0]) <= upto:
            msg = self.waiting.popleft()
            if self.phase == 'CRUISE':
                self.scan_one(msg, hist)

    def scan_one(self, msg, hist):
        self.lidar = self.lidar or lidar_mount(
            self.buf, msg.header.frame_id, self.p['laser_yaw_offset_deg']
        )
        if self.lidar is None:
            return
        robot = relative(
            self.start, pose_at(hist, stamp(msg), self.odom)
        )  # 스캔 시각 자세 (출발 기준)
        sensor = compose(robot, self.lidar)
        pts = scan_points(msg, sensor, REAL_NEAR if self.p['near_correction'] else None)
        if hit := self.core.scan(
            pts, robot, sensor[:2]
        ):  # 차체 앞 / 칸 쪽 옆 guard_gap 안에 물체
            self.fail(hit)

    def wait_odom(self, t):
        """Wait until odom and a scan stamped at or after t have come, at most
        image_period (the next image is due then; without them the latest odom is
        used, as before).
        """
        with self.odom_cv:
            self.odom_cv.wait_for(
                lambda: self.hist and self.hist[-1][0] >= t and self.scan_t >= t,
                self.p['image_period'],
            )

    def shot(self, msg):
        """Return (rgb, robot pose in the search frame at the image time) of image msg,
        or None when it is stamped within image_period of the last one or cannot be
        read.
        """
        t = stamp(msg)
        if t - self.img_t < self.p['image_period']:
            return None
        self.img_t = t
        self.wait_odom(t)
        odom = relative(self.start, pose_at(tuple(self.hist), t, self.odom))
        rgb = to_rgb(self.bridge, msg, self.p['compressed'], self.get_logger())
        return None if rgb is None else (rgb, odom)

    def on_image(self, msg):
        c = self.core
        if self.phase != 'CRUISE' or self.odom is None or c.scans < self.p['min_scans']:
            return
        with self.lock:  # 이 영상을 처리할 때까지 뒤에 찍힌 스캔은 기다림
            if (got := self.shot(msg)) is None:
                return
            self.take(stamp(msg))  # 이 영상보다 먼저 찍힌 스캔부터
            if self.core is not c or self.phase != 'CRUISE':
                return  # 그 사이 새 탐색 / 끝남
            done = c.image(*got, self.now())  # 선 지도, 차선, 후보, 확정, 줄 끝
            for text in c.log:
                self.get_logger().info(text)
            if done:
                self.stop_t = self.now()
                self.set_phase('STOP')
            self.publish_record('image', img=stamp(msg), lines=c.lines)  # 판단 근거

    @contextmanager
    def unless_busy(self):
        """Yield True with the lock held when the image line is not changing the
        search, else False (the node's timer then only steers).
        """
        free = self.lock.acquire(blocking=False)
        try:
            yield free
        finally:
            if free:
                self.lock.release()
