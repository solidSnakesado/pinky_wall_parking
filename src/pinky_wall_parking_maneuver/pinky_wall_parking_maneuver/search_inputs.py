"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/search_inputs.py

탐색 센서 입력 (odom, 스캔, 영상)

역할: odom 기록 (on_odom), 스캔 -> 찍힌 시각 자세로 점 -> SearchCore.scan (가까운 물체면 정지, on_scan), 영상 ->
      SearchCore.image (칸 확정이면 STOP, on_image; 영상 간격·찍힌 시각 자세·풀기 = shot, 직각 탐색의
      확정 뒤 다시 재기도 씀). (slot_search_node.py 의 SlotSearchNode 가 상속, 파일 200 줄 규칙)
"""

# --- ROS 2, 외부 라이브러리 -------------------------------------------------------
from pinky_wall_parking_perception.line_extraction import (
    REAL_NEAR,  # 실물 근거리 보정표
)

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
    """Sensor callbacks of the search (mixin for SlotSearchNode, uses its
    attributes).
    """

    def on_odom(self, msg):
        self.odom = (
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            yaw_of(msg.pose.pose.orientation),
        )
        self.hist.append((stamp(msg), *self.odom))  # 약 20 s (30 Hz)

    def on_scan(self, msg):
        if self.odom is None or self.phase != 'CRUISE':
            return
        self.lidar = self.lidar or lidar_mount(
            self.buf, msg.header.frame_id, self.p['laser_yaw_offset_deg']
        )
        if self.lidar is None:
            return
        robot = relative(
            self.start, pose_at(self.hist, stamp(msg), self.odom)
        )  # 스캔 시각 자세 (출발 기준)
        sensor = compose(robot, self.lidar)
        pts = scan_points(msg, sensor, REAL_NEAR if self.p['near_correction'] else None)
        if hit := self.core.scan(
            pts, robot, sensor[:2]
        ):  # 차체 앞 / 칸 쪽 옆 guard_gap 안에 물체
            self.fail(hit)

    def shot(self, msg):
        """Return (rgb, robot pose in the search frame at the image time) of image msg,
        or None when it comes within image_period of the last one or cannot be read.
        """
        if self.now() - self.img_t < self.p['image_period']:
            return None
        self.img_t, odom = (
            self.now(),
            relative(self.start, pose_at(self.hist, stamp(msg), self.odom)),
        )
        rgb = to_rgb(self.bridge, msg, self.p['compressed'], self.get_logger())
        return None if rgb is None else (rgb, odom)

    def on_image(self, msg):
        c = self.core
        if (
            self.phase != 'CRUISE'
            or self.odom is None
            or c.scans < self.p['min_scans']
            or (got := self.shot(msg)) is None
        ):
            return
        done = c.image(*got, self.now())  # 선 지도, 차선, 후보, 확정, 줄 끝
        for text in c.log:
            self.get_logger().info(text)
        if done:
            self.stop_t = self.now()
            self.set_phase('STOP')
        self.publish_record(
            'image', img=stamp(msg), lines=c.lines
        )  # 이 영상의 판단 근거
