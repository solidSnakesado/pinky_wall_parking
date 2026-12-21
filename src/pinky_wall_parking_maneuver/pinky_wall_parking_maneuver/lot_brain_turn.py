"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_brain_turn.py

U 턴 마지막 구간에서도 줄 고르기를 학습 모델에게 묻기 (사용자 12-19: U 턴 도중에만 닿는 칸도 모델이,
지금 주차장만이 아니라 다른 주차장 모양에서도 같은 방식으로)

역할: LotBrainRow (lot_brain_row.py) 가 상속하는 부분, 모델이 고를 때 (use_brain) 만. ROS 미사용.
      - uturn_ask (lot_lower.lower_leg 가 부름): 마지막 U 턴 구간을 계획하는 자리에 서서 그 뒤 차로 (출구 차로)
        상태로 바꾸고 brain_turn 기록 (지금 지도 자세 + odom: 모델 프로그램이 이 자리에서 그 차로 그림을 시작하고
        바로 물음). 답은 줄 끝 기다림과 같은 고리 (lot_brain_row.brain_row_step, WAIT) 로 기다림. 이 자리에서
        닿지 않는 칸 = 지나간 칸
      - 왼쪽·오른쪽 = 그쪽 줄의 닿는 첫 칸 (lot_brain.brain_act). 직각 줄의 닿음·올라서는 길 = U 턴 바로 붙기와
        같은 길 (lot_lower 가 줄마다 낸 join_line: 몸이 칸 줄 경계를 넘지 않음)
      - 보기 (4, 5) = 그 자리에서 고개 돌려 본 뒤 다시 물음 (lot_brain_look)
      - 직진, 못 하는 선택 (후진 포함: 도는 중엔 뒤로 물러날 차로가 없음), 답 없음 = 차로 가운데 선으로
        (lot_lower.lower_center, 모델이 없을 때의 길)
      칸 이름·주차장 숫자 없음: 닿음은 경로 계산, 쪽은 차로 방향 기준 (lot_brain.side_slot).
실행: 라이브러리 (lot_brain_row, test_lot_brain_turn)
"""

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.lot_brain_look import LotBrainLook  # 제자리 보기
from pinky_wall_parking_maneuver.lot_look import slot_boxes  # 칸 이름
from pinky_wall_parking_maneuver.lot_route import exit_goal, heading  # 출구 차로


class LotBrainTurn(LotBrainLook):
    """Ask the model at the last U-turn leg (mixin of LotBrainRow)."""

    uturn_q = None  # 묻는 중인 U 턴 자리: (줄 이름들, 가운데 선 길, {줄: 탐색 선 길})

    def uturn_ask(self, odom, names, center, joins):
        """Stand at the last U-turn leg on the exit lane state and ask the model
        (see the file header); center / joins = (gears, map pose) onto the lane
        center line / each row search line. Return True.
        """
        self.uturn_q = (list(names), center, joins)
        self.lane, self.yaw = list(names), heading(self.lot.out)[1]
        self.lane_way, self.lane_out = exit_goal(self.lot.out), True
        self.lane_after, self.at = None, None
        self.brain_lane = 'TO_EXIT'  # 차로 시작 기록 대신 brain_turn (그림을 여기부터)
        self.passed = {
            (n, s)
            for n in names
            for s, _ in slot_boxes(self.lot, n, self.yaw)
            if self.join_reach(n, s, odom) is None
        }
        self.brain_wait = self.t
        pose = self.to_map(odom)
        self.go(
            'TO_EXIT',
            'brain_turn',
            map=[float(v) for v in pose],
            odom=[float(v) for v in odom],
            passed=sorted(f'{n}:{s}' for n, s in self.passed),
        )
        return True

    def uturn_on(self, why):
        """Leave the U-turn onto the lane center line (forward, cannot, no answer)."""
        names, center, _ = self.uturn_q
        self.uturn_q = None
        self.record('brain_turn_on', why=why)
        self.lower_center(names, center)
        return False

    def row_join(self, name, odom):
        """At the U-turn: the U-turn join onto row name's search line (lot_lower)."""
        if self.uturn_q is not None and name in self.uturn_q[2]:
            return self.uturn_q[2][name]
        return super().row_join(name, odom)

    def join_search(self, odom):
        """At the U-turn: join the picked row by its U-turn join (lot_lower)."""
        if self.uturn_q is not None and self.uturn_q[2].get(self.row, (None,))[0]:
            return self.uturn_q[2][self.row]
        return super().join_search(odom)
