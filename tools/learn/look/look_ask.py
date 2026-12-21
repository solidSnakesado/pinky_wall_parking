"""tools/learn/look/look_ask.py - 한 차로를 달리며 모델에게 물을 그림을 쌓고, 물을 때를 정하기

역할: 시뮬 주행의 모델 노드 (look_pick_node.py) 와 녹화로 학습 자료를 만드는 도구 (look_sim_data.py) 가 같은
      규칙으로 그림을 쌓고 묻게 한 곳에 둔다 (자세는 부르는 쪽이 줌: 노드 = odom, 도구 = 기록 + ground_truth).
      - start(state): 차로 시작 = 그림 새로 (차로 길이 = preset 과 지도 줄 끝 중 긴 값)
      - record(r): 주행 기록 (lot_drive/debug) 으로 물을 때를 바꿈
        row_pick (모델이 고른 줄) = 그 줄에 가 있는 동안 안 물음,
        brain_row_end = 그쪽 간 횟수 + 1 뒤 그 자리 (탐색 선) 에서 바로 물음,
        brain_turn (U 턴 마지막 구간, 12-19) = 차로 밖 (옆 자리가 커도) 바로 한 번 물음,
        brain_look ~ brain_look_end (제자리 보기, 12-19) = 도는 동안 그림만 쌓고 끝나면 그 자리에서 바로 물음,
        brain_back ~ brain_resume = 후진 중 안 물음 (끝나면 바로 물음), 차로를 떠나면 끝
      - scan / image: 차로 자세의 스캔 점·영상을 그림에 넣음 (어느 자리·방향이든 그림 안 칸만: U 턴 중에도).
        image 는 물을 때면 모델 입력 (look_bag.observe) 을 줌 = 차로 위 (옆 edge 안) 를 step 갈 때마다
좌표: 차로 좌표 (look_lane.lane_frame). 자세 = (x, y, 차로 방향과의 각 rad).
실행: 라이브러리 (look_pick_node.py, look_sim_data.py, test_look_ask.py)
"""

# --- 이 폴더 -----------------------------------------------------------------------
from look_bag import observe  # 모델 입력
from look_floor import Floor  # 녹화 그림
from look_lane import lane_frame  # 차로 좌표
from look_seen import row_cells, row_end  # 줄 선 (인식 기록), 줄 끝

LANES = ('ENTER', 'TO_EXIT')  # 차로 가운데 주행 상태 (위, 아래 차로)


class LaneAsk:
    """The picture of the lane being driven and when to ask the model."""

    def __init__(self, cfg, view, lot, presets):
        self.cfg, self.view, self.lot, self.presets = cfg, view, lot, presets
        self.step, self.edge = cfg['drive']['step'], cfg['row']['entrance'][0]
        self.lane = None

    def start(self, state):
        """Begin lane state (ENTER / TO_EXIT): a new picture."""
        frame, side = lane_frame(self.lot, state), self.cfg['grid']['side']
        end = row_end(self.lot, frame, self.edge, side)  # 지도 줄 끝
        length = max(self.cfg['presets'][self.presets[state]]['length'], end)
        floor = Floor(self.view, length, self.cfg)
        self.lane = {'state': state, 'frame': frame, 'length': length, 'floor': floor}
        self.lane.update(start=None, top=None, asked=None, backed=0.0, back=False)
        self.lane.update(away=0, tried={1: 0, -1: 0}, now=False, spin=0, looked=[])
        self.lane['rows'] = row_cells(floor, self.lot, frame, self.edge)
        return self.lane

    def record(self, r):
        """Follow one lot_drive/debug entry (see the file header)."""
        L = self.lane
        if L is None:
            return
        ev, rule = r['event'], (r.get('decision') or {}).get('rule', '')
        if ev == 'row_pick' and 'model' in rule:  # 모델이 고른 줄로: 그림은 계속 쌓음
            L['away'] = 1 if 'left' in rule else -1
        elif ev == 'brain_turn':  # U 턴 마지막 구간: 이 자리에서 바로 한 번
            L.update(now=True, asked=None)
        elif ev == 'brain_look':  # 제자리 보기: 도는 동안 안 물음 (그림은 쌓음)
            L.update(spin=1 if r.get('side') == 'left' else -1, spin_at=None)
        elif ev == 'brain_look_end':  # 보기 끝: 이 자리에서 바로 한 번
            L.update(spin=0, now=True, asked=None)
        elif ev == 'brain_row_end':  # 그 줄 끝: 바로 묻기
            L['tried'][L['away']] += 1  # 탐색 선이 차로 밖일 수 있음 (M 0.154, try14)
            L.update(away=0, asked=None, now=True)
        elif r['state'] != L['state'] and not L['away']:  # 차로를 떠남 (U 턴 / 끝)
            self.lane = None
        elif ev == 'brain_back':
            L['back'], L['backed'] = True, L['backed'] + float(r.get('length', 0.0))
        elif ev == 'brain_resume':  # 후진 끝: 바로 한 번 묻기
            L['back'], L['asked'] = False, None

    def scan(self, points, pose):
        """Put the scan hits (robot frame) seen at the lane pose into the picture."""
        if self.lane is not None:
            self.lane['floor'].hit(points, pose)

    def image(self, img, pose):
        """Put the gray camera picture (undistorted) seen at the lane pose into the
        floor picture. Return the model input if it is time to ask, else None.
        """
        L, (x, y, _) = self.lane, pose
        if L is None or x > L['length']:
            return None  # 차로 끝을 지남 (그림 밖 자리도 그림 안 칸은 봄: U 턴 자리 옆 0.62, try13)
        L['floor'].see(img, pose)
        L['start'] = x if L['start'] is None else L['start']
        L['top'] = x if L['top'] is None else max(L['top'], x)
        if L[
            'spin'
        ]:  # 제자리 보기 중: 그림만. 처음 자리 = 본 자리 (정답의 되풀이 막기)
            if L['spin_at'] is None:
                L['spin_at'] = (L['spin'], x, y)
                L['looked'].append(L['spin_at'])
            return None
        if L['back'] or L['away'] or (abs(y) > self.edge and not L['now']):
            return None  # 줄 쪽으로 감 (U 턴 자리·줄 끝·보기 끝만 차로 밖에서 물음)
        if not L['now'] and L['asked'] is not None and x < L['asked'] + self.step:
            return None
        L['now'] = False
        L['asked'], tried = x, (L['tried'][1] / 3, L['tried'][-1] / 3)
        memory = (L['top'] - x, L['backed'])
        return observe(L['floor'], pose, -L['start'], memory, tried)


__all__ = ['LANES', 'LaneAsk']
