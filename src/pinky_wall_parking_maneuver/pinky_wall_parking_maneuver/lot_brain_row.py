"""src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_brain_row.py

모델이 고른 줄을 빈 칸 없이 끝까지 본 뒤: 그 줄 끝에서 모델에게 다시 묻기 (사용자 12-18 네 단계 승인)

역할: LotBrain (lot_brain.py) 이 상속하는 부분. 사용자 의도 = 비전으로 본 줄을 기억해 두고, 한쪽에 빈 자리가
      없으면 "오기 전에 봤던 다른 쪽도 봐야겠다" 로 이어짐. 정해진 순서나 차로 가운데로의 강제 복귀는 없음.
      - 모델이 줄을 고르면 (brain_keep) 떠나는 차로 (상태, 줄 이름, 방향, 끝, 출구 여부) 를 기억
      - 그 줄 탐색이 빈 칸 없이 끝나면 (after_row) 그 자리에 서서 차로 상태로 돌아가고 brain_row_end 기록
        (지금 지도 자세 + odom = 모델 프로그램이 자세를 다시 맞춤). 그 자리에서 닿지 않는 칸은 지나간 칸
      - 모델의 답 (brain_row_step):
          왼쪽 / 오른쪽 / 후진 = 차로에서와 같은 동작 (lot_brain.brain_act: 그 줄의 닿는 첫 칸, 지나친 빈 칸까지
          곧게 후진). 본 다른 쪽 줄로 그 자리에서 바로 감
          직진 또는 못 하는 선택 = 그 자리에서 차로 끝까지 전진 길 (가며 차로 가운데 쪽으로, 모델이 계속 고름)
      - 모델이 WAIT 안에 답을 안 하거나 차로 끝까지 갈 길이 없으면 지금 규칙대로 (U 턴 / 출구)
실행: 라이브러리 (lot_brain, test_lot_brain_row)
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 자리

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.lot_brain_turn import LotBrainTurn  # U 턴에서 묻기
from pinky_wall_parking_maneuver.lot_look import slot_boxes  # 칸 이름
from pinky_wall_parking_maneuver.lot_route import at_speed, forward  # 전진 길

FRESH = 1.0  # 이보다 오래된 선택은 버림 (s, 지금 자리의 판단이 아님)
WAIT = 3 * FRESH  # 줄 끝에서 모델 답을 기다리는 한도 (s, 넘으면 규칙대로)


class LotBrainRow(LotBrainTurn):
    """Ask the model again at the end of a model-picked row (mixin of LotBrain)."""

    brain_ctx = None  # 모델이 고른 줄로 떠난 차로 (줄 끝에서 돌아옴)
    brain_wait = None  # 줄 끝에서 답을 기다리기 시작한 시각 (None = 안 기다림)

    def brain_keep(self):
        """Remember the lane the robot leaves onto a model-picked row."""
        way = (self.state, list(self.lane), self.yaw, self.lane_way, self.lane_out)
        self.brain_ctx = way

    def after_row(self, reason, odom):
        """A row searched to its end without a free slot: if the model picked it,
        stand there back on the lane and ask the model again (see the header).
        """
        ctx, self.brain_ctx = self.brain_ctx, None
        if self.brain is None or ctx is None or odom is None:
            return super().after_row(reason, odom)
        state, self.lane, self.yaw, self.lane_way, self.lane_out = ctx
        self.lane_after, self.at, self.brain_wait = None, None, self.t
        self.passed = {
            (n, s)
            for n in self.lane
            for s, _ in slot_boxes(self.lot, n, self.yaw)
            if self.join_reach(n, s, odom) is None
        }
        pose = self.to_map(odom)
        self.go(
            state,
            'brain_row_end',
            reason=reason,
            map=[float(v) for v in pose],
            odom=[float(v) for v in odom],
        )
        return None

    def brain_row_step(self, odom):
        """Wait at the row end for the model's pick and act on it. Return True (the
        robot stands this tick) unless the lane center drive ended.
        """
        p = self.brain_take()
        if p is None:
            if self.t - self.brain_wait <= WAIT:
                return True
            self.brain_wait = None
            self.record('brain_timeout', wait=WAIT)
            if self.uturn_q is not None:  # U 턴 자리: 가운데 선으로 (lot_brain_turn)
                return self.uturn_on('no answer')
            self.lane = None
            self.after_row('model did not answer at the row end', odom)
            return True
        self.brain_wait = None
        looks = {n: self.eye(n, self.yaw) for n in self.lane}
        if p['a'] != 0 and not (p['a'] == 3 and self.uturn_q is not None):
            ended, done = self.brain_act(odom, looks, p, waiting=True)
            if done:
                self.uturn_q = self.uturn_q if p['a'] >= 4 else None  # 보기 = 또 물음
                return ended
        else:
            self.brain_note(p, 'on' if p['a'] == 0 else 'cannot')
        if self.uturn_q is not None:
            return self.uturn_on('forward' if p['a'] == 0 else 'cannot')
        cp = at_speed(self.cp, self.cruise)
        gears = forward(odom, self.to_odom(self.lane_way), cp)
        if not gears:  # 차로 끝까지 갈 길 없음: 규칙대로
            self.lane = None
            self.after_row('no way on along the lane from the row end', odom)
            return True
        self.at = np.asarray(odom[:2], float)
        self.drive(self.state, 'brain_on', gears, self.lane_way, cp)
        return False
