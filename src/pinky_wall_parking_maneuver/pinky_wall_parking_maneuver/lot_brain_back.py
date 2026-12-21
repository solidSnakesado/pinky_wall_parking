"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_brain_back.py

모델의 후진 선택 (3) 을 하는 부분: 지나친 빈 칸에 다시 닿는 자리까지 곧게 후진한 뒤 차로 끝까지 다시 달림

역할: LotBrain (lot_brain.py) 이 상속하는 부분 (lot_brain.py 에서 나눔, 파일 200 줄 규칙). ROS 미사용.
      학습 환경 (tools/learn/look/look_rows.back_spot) 과 같은 규칙 (12-20 사용자 카드 "한 기준으로 묶기"):
      - 칸: 라이다가 본 지나친 빈 칸 (slot_passed) 중 칸 앞 선 (로봇이 먼저 만나는 선) 이 그림 뒤쪽 폭
        (back_window) 안인 칸 (학습 환경: 칸 시작 선이 창 뒤쪽 안. 전에는 칸 가운데로 재 반 칸 길이만큼 달랐음)
      - 닿음: 다가가기와 같은 join_reach (붙는 자리가 칸 앞 선보다 join_lead 앞, lot_reach). 전에는 규칙
        reach (lead_min = 카메라 믿을 거리) 라 학습 환경 (다가가기와 같은 닿음) 보다 더 물러났음
      - 범위: 판단 구간 (lane_after 를 지난 자리, lot_center.center_step 이 선택을 받는 곳) 안만.
        학습 환경: 출발 자리 (판단 시작) 보다 뒤로는 안 물러남. 전에는 이 한도가 없어 판단 구간 앞까지
        물러난 뒤 선택을 못 받은 채 다시 지나쳐 후진을 되풀이함 (12-20 try15)
      - 후진 거리: 한 판단 걸음 (ask_step) 더 가도 닿는 자리 = 학습 back_spot 과 같음 (12-20 r15·r27·r28: 닿음
        경계에 딱 서면 1 cm 차이로 정답이 갈려 모델이 입구 앞에서 후진을 되풀이; 전에는 두 격자 = 따라가기
        오차만, 한 걸음이 그것도 덮음), 한도 = room(odom) = 지금
        라이다로 본 뒤쪽 빈 거리 (lot_guard.back_room; 12-18 try4 사용자: 정한 숫자 대신 뒤로 얼마나 갈
        수 있는지 보고 정함). 후진 중 뒤 감시 = lot_guard (swept_hit)
      못 하면 brain 기록에 까닭 (back_why) 을 남김.
실행: 라이브러리 (lot_brain, test_lot_brain_back)
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 벡터

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.lot_look import slot_boxes  # 칸 자리
from pinky_wall_parking_maneuver.lot_route import at_speed, forward  # 전진 길


class LotBrainBack:
    """The model's back up pick (mixin of LotBrain)."""

    backing, back_why = False, {}

    def brain_resume(self, odom):
        """While a model back up runs, do nothing else (return True); when it ends,
        drive the lane center on to its end (event brain_resume, not center: the model
        program starts a lane on center).
        """
        if not self.backing:
            return False
        if self.follow.done:
            self.backing, self.at = False, None
            cp = at_speed(self.cp, self.cruise)
            end = self.to_odom(self.lane_way)
            self.drive(
                self.state, 'brain_resume', forward(odom, end, cp), self.lane_way, cp
            )
            self.passed = {k for k in self.passed if self.join_reach(*k, odom) is None}
        return True

    def back_free(self, odom, looks):
        """Return the passed slots seen free whose front line is inside the picture's
        back window (see the header).
        """
        x, y, a = self.to_map(odom)
        u, pos = np.array([np.cos(a), np.sin(a)]), np.array([x, y])
        box = {
            (n, s): b
            for n in self.lane or []
            for s, b in slot_boxes(self.lot, n, self.yaw)
        }
        return [
            k
            for k in self.passed
            if looks.get(k[0], {}).get(k[1]) == 'free'
            and k in box
            and (pos - np.asarray(box[k][:2], float)) @ u + box[k][4] / 2
            <= self.back_window
        ]

    def back_length(self, odom, looks):
        """Return how far to back up (m) to reach again the nearest passed free slot
        (back_free) inside the decision zone and the room behind seen now; or None.
        """
        free = self.back_free(odom, looks)
        room = self.room(odom) if free else 0.0
        self.back_why = {  # 지나친 칸의 라이다 판단, 뒤 빈 거리, 판단 구간 끝에 닿음
            'passed': {
                f'{n}:{s}': looks.get(n, {}).get(s) for n, s in sorted(self.passed)
            },
            'free': [f'{n}:{s}' for n, s in free],
            'room': round(float(room), 3),
            'zone': True,
        }
        for k in np.arange(self.cell, room + self.cell / 2, self.cell):
            if not self.passed_pose(self.one_more(odom, -k), self.lane_after):
                self.back_why['zone'] = False  # 판단 구간 앞으로는 안 물러남
                return None
            # 한 판단 걸음 더 가도 닿는 자리
            back = self.one_more(odom, self.ask_step - k)
            if any(self.join_reach(n, s, back) is not None for n, s in free):
                return float(k)
        return None

    def brain_back(self, odom, k):
        """Back straight k (m) along the robot heading; then brain_resume."""
        u = np.array([np.cos(odom[2]), np.sin(odom[2])])
        s = np.arange(0.0, k + self.cp.step / 2, self.cp.step)
        pts = np.column_stack(
            [np.asarray(odom[:2]) - np.outer(s, u), np.full(len(s), odom[2])]
        )
        goal = self.to_map((*map(float, pts[-1, :2]), float(odom[2])))
        self.backing = True
        self.drive(
            self.state, 'brain_back', [(pts, -1)], goal, at_speed(self.cp, self.cruise)
        )
        return False
