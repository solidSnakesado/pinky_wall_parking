"""tools/learn/look/test_look_bag.py - 녹화 영상으로 만드는 모델 입력 그림 (look_floor, look_bag) 시험

역할: 진짜 녹화 없이 확인: 차로 바닥에 선을 정해 두고, 카메라 모델로 그 바닥을 찍은 영상을 만들어
      (화소마다 바닥 자리 -> 선이면 밝게) 녹화 메시지 (CDR) 꼴로 넣는다.
      - 풀기: 압축 안 된 영상 메시지를 풀면 넣은 화소가 그대로 나온다
      - 그림: 로봇이 비스듬히 서 있어도 선은 차로 좌표의 제자리에 그려진다 (선 칸은 밝고 그 옆은 어둡다)
      - 라이다: 거리 안의 점만, 차로 반대쪽으로 면 두께만큼 그려진다
      - 한 바퀴: 가짜 녹화 (영상 + 자세 + 스캔, 자세 축은 차로와 어긋남) 를 읽어 차로 끝까지 step 마다 한 번씩 모델에게 묻고, 모델이
        받는 그림 모양은 학습 때와 같다
실행: cd ~/pinky_wall_parking && python3 -m pytest -q tools/learn/look/test_look_bag.py
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import json  # 주행 기록
import struct  # 메시지 만들기
from types import SimpleNamespace  # 인자 묶음

# --- 외부 라이브러리 ---------------------------------------------------------------
import look_bag  # 시험 대상
import numpy as np  # 배열
from look_env import N_ACT  # 행동 수
from look_floor import Floor  # 시험 대상
from look_lidar import HIT, SWEPT  # 라이다 그림 값
from look_scene import REPO, load_cfg  # 설정
from look_view import View, shape  # 시야, 그림 모양

CFG = load_cfg()
VIEW = View('', CFG['grid'])  # 시뮬 카메라
LINE_Y, LINE_X = -0.185, (0.62, 1.34)  # 오른쪽 평행 줄의 차로 쪽 선 (v28 위 차로 꼴)
BACK, LENGTH = 0.4, CFG['presets']['v28_upper']['length']
TILT = 0.05  # 자세 기록 축과 차로의 각 (rad)
LOT = f'{REPO}/src/pinky_wall_parking_sim/config/lot_v28_map.yaml'


class Msg:
    """Little-endian CDR writer (the inverse of bag_read.Cdr)."""

    def __init__(self, t=None):
        self.b = bytearray(4)
        if t is not None:  # 머리 (시각, 틀 이름)
            self.put('iI', 4, int(t), int(round((t - int(t)) * 1e9)))
            self.text('frame')

    def put(self, fmt, n, *v):
        self.b += bytes((-(len(self.b) - 4)) % n) + struct.pack('<' + fmt, *v)
        return self

    def text(self, s):
        self.put('I', 4, len(s) + 1).b += s.encode() + b'\0'
        return self


def photo(pose):
    """Return the camera image (h, w, 3) of the floor line seen from the lane pose."""
    w, h = VIEW.cam.size
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    pts, ok = VIEW.cam.ground(u.ravel(), v.ravel())
    x = pose[0] + pts[:, 0] * np.cos(pose[2]) - pts[:, 1] * np.sin(pose[2])
    y = pose[1] + pts[:, 0] * np.sin(pose[2]) + pts[:, 1] * np.cos(pose[2])
    on = ok & (abs(y - LINE_Y) < 0.005) & (x > LINE_X[0]) & (x < LINE_X[1])
    return np.repeat((on * 255).astype(np.uint8).reshape(h, w, 1), 3, axis=2)


def image_msg(t, pix):
    m = Msg(t).put('II', 4, *pix.shape[:2]).text('rgb8').put('B', 1, 0)
    return bytes(
        m.put('I', 4, pix.shape[1] * 3).put('I', 4, pix.size).b + pix.tobytes()
    )


def test_a_raw_image_message_decodes_to_the_same_pixels():
    pix = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    t, out, enc = look_bag.dec_raw_image(image_msg(12.5, pix))
    assert (t, enc) == (12.5, 'rgb8') and np.array_equal(out, pix)
    assert look_bag.gray(out, enc).shape == (4, 6)


def test_a_line_seen_at_an_angle_lands_on_its_lane_cells():
    floor = Floor(VIEW, LENGTH, CFG)
    for pose in [(0.3, 0.02, 0.0), (0.5, -0.02, np.radians(-12)), (0.7, 0.0, 0.1)]:
        floor.see(photo(pose)[:, :, 0], pose)
    i, j, _ = floor.index([0.9, 1.0, 1.1], [LINE_Y] * 3)
    seen = np.isfinite(floor.best)
    assert seen[i, j].all() and (floor.gray[i, j] == 255).all()
    for d in (-4, 4):  # 선에서 4 칸 옆은 바닥
        assert seen[i + d, j].all() and (floor.gray[i + d, j] == 0).all()
    assert floor.window(0.7).shape == shape(CFG)


def test_lidar_points_in_range_are_drawn_with_the_face_away_from_the_lane():
    floor, far = Floor(VIEW, LENGTH, CFG), CFG['object']['lidar_range'] + 0.1
    floor.hit(np.array([[0.3, 0.203], [0.3, -0.203], [far, 0.0]]), (0.5, 0.0, 0.0))
    rows, cols = np.nonzero(floor.lidar == HIT)
    n = int(round(CFG['object']['face'] / CFG['grid']['cell']))
    assert len(rows) == 2 * n and set(cols) == {int(floor.index(0.8, 0.0)[1])}
    i = [int(floor.index(0.8, y)[0]) for y in (-0.203, 0.203)]
    assert rows.min() == i[0] - (n - 1) and rows.max() == i[1] + (n - 1)
    swept = floor.lidar == SWEPT  # 로봇 -> 점 사이 (12-20), 거리 밖 점 쪽은 없음
    for y in (-0.203, 0.203):  # 빛 가운데
        assert swept[floor.index(0.65, y / 2)[:2]]
    assert not swept[floor.index(0.5 + far - 0.2, 0.0)[:2]]


def test_a_recorded_drive_asks_the_model_at_every_step_along_the_lane(monkeypatch):
    from look_env import LookEnv
    from stable_baselines3 import PPO

    msgs, xs = [], np.arange(0.003, BACK + LENGTH + 0.2, 0.02)  # 칸 경계를 피한 자리
    for k, x in enumerate(xs):  # 출발 기준 x (차로 시작은 BACK 앞)
        t = 1.0 + k
        c, s = np.cos(TILT), np.sin(TILT)  # 자세 기록의 축이 차로와 어긋나 있어도 됨
        pose = Msg(t).put('6d', 8, 1 + x * c, 2 + x * s, 0, 0, 0, np.sin(TILT / 2))
        msgs.append((look_bag.TRUTH, t, bytes(pose.put('d', 8, np.cos(TILT / 2)).b)))
        msgs.append((look_bag.IMAGE, t, image_msg(t, photo((x - BACK, 0.0, 0.0)))))
        scan = Msg(t).put('7f', 4, 0.0, 0.0, np.pi / 2, 0.0, 0.0, 0.05, 5.0)
        msgs.append(
            ('/scan', t, bytes(scan.put('I', 4, 4).put('4f', 4, 0.3, 0.2, 9, 0.3).b))
        )
    frame = look_bag.lane_frame(
        LOT
    )  # 주행 기록: 고치기 전 자세는 틀리고, 고친 뒤는 맞음
    for k, event, ok in (
        (0, 'go', False),
        (3, 'arrow_fix', False),
        (3, 'start', False),  # 고친 틱의 기록 = 아직 고치기 전 자세
        (5, 'pick', True),
    ):
        true = look_bag.compose(frame, (xs[k] - BACK, 0.0, 0.0))
        rec = {
            't': 1.0 + k,
            'event': event,
            'arrow': 'a',
            'pose': true if ok else [9, 9, 9],
        }
        msgs.append((look_bag.DEBUG, 1.0 + k, bytes(Msg().text(json.dumps(rec)).b)))
    monkeypatch.setattr(look_bag.glob, 'glob', lambda p: ['x.mcap'])
    monkeypatch.setattr(look_bag, 'read_mcap', lambda f, topics: msgs)
    model = PPO('MultiInputPolicy', LookEnv(CFG), n_steps=8, batch_size=8, device='cpu')
    arg = SimpleNamespace(lot=LOT, preset='v28_upper', scan='/scan', drop=[])
    rows = look_bag.replay('bag', model, VIEW, CFG, arg)
    assert len(rows) == int(round(LENGTH / CFG['drive']['step']))  # 0 ~ 끝 한 걸음 전
    (x, y, _), act, probs, pic = rows[-1]
    assert x <= LENGTH and abs(y) < 1e-4 and act in range(N_ACT)
    assert abs(rows[0][0][0] - (xs[20] - BACK)) < 1e-4 and abs(rows[0][0][2]) < 1e-4
    assert abs(sum(probs) - 1.0) < 1e-5 and pic.shape == shape(CFG)
    assert pic[0].max() == 255 and pic[2].max() == 255  # 선과 라이다 점이 그림에
    assert rows[0][3][1, :, :80].max()  # 출발 뒤쪽도 본 곳 (차로 시작 전에 봄)
    arg.drop = ['lidar', 'before']  # 원인 가르기: 라이다 비움, 차로 시작 전은 안 봄
    first = look_bag.replay('bag', model, VIEW, CFG, arg)[0][3]
    assert first[2].max() == 0 and first[1, :, :80].max() == 0 and first[1].max()
