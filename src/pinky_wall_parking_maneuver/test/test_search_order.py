"""src/pinky_wall_parking_maneuver/test/test_search_order.py

탐색 센서 입력의 찍힌 시각 순서 처리 시험 (search_inputs)

시험: 밀림 없는 입력 = 예전과 같은 호출·자세 / odom 을 기다리는 스캔 / 영상이 먼저 찍힌 스캔부터
      처리하고 그 시각 자세를 씀 / 영상 간격 = 찍힌 시각 / odom 이 안 오면 image_period 뒤 최신 odom /
      영상 처리 중이면 판단 주기는 쉼 (unless_busy)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import threading  # odom 이 늦게 오는 줄
import time  # 기다림
from types import SimpleNamespace as NS  # 가짜 메시지

# --- 외부 라이브러리 ---------------------------------------------------------------
import pytest  # 비교
from pinky_wall_parking_maneuver.search_inputs import SearchInputs  # 시험 대상

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver import search_inputs


def head(t):
    return NS(stamp=NS(sec=int(t), nanosec=round((t - int(t)) * 1e9)), frame_id='l')


def odom_msg(t, x):
    q = NS(x=0.0, y=0.0, z=0.0, w=1.0)
    return NS(header=head(t), pose=NS(pose=NS(position=NS(x=x, y=0.0), orientation=q)))


def msg(t):
    return NS(header=head(t))


class Core:
    """Records what the search got: ('scan', t, x) / ('image', t, x)."""

    def __init__(self):
        self.calls, self.scans, self.log, self.lines = [], 0, [], []

    def scan(self, pts, robot, sensor):
        self.calls.append(('scan', pts, round(robot[0], 6)))
        self.scans += 1

    def image(self, rgb, robot, now):
        self.calls.append(('image', rgb, round(robot[0], 6)))
        return False


class Fake(SearchInputs):
    def __init__(self, period=0.2):
        self.p = {
            'image_period': period,
            'min_scans': 0,
            'laser_yaw_offset_deg': 0.0,
            'near_correction': False,
            'compressed': True,
        }
        self.phase, self.odom, self.start = 'CRUISE', None, (0.0, 0.0, 0.0)
        self.core, self.lidar, self.buf, self.bridge = Core(), (0.0, 0.0, 0.0), 0, 0
        self.records = []
        self.setup_inputs()

    def now(self):
        return 0.0

    def get_logger(self):
        return NS(info=lambda text: None)

    def publish_record(self, event, **extra):
        self.records.append((event, extra.get('img')))

    def set_phase(self, phase):
        self.phase = phase

    def fail(self, hit):
        pass


@pytest.fixture(autouse=True)
def plain(monkeypatch):
    """Scan points = the scan stamp, rgb = the image stamp (core sees which msg)."""
    monkeypatch.setattr(
        search_inputs, 'scan_points', lambda m, s, n: round(search_inputs.stamp(m), 3)
    )
    monkeypatch.setattr(
        search_inputs, 'to_rgb', lambda b, m, c, g: round(search_inputs.stamp(m), 3)
    )


def test_in_order_input_same_as_before():
    # 밀림 없음 (메인 PC): odom 이 먼저, 같은 시각 스캔·영상 = 받자마자 처리, 자세 = 그 odom
    n = Fake()
    for i in range(1, 6):
        t = 1.0 + 0.125 * i  # 영상 0.25 s 간격 (2 진수로 딱 맞음)
        n.on_odom(odom_msg(t, 10 * t))
        n.on_scan(msg(t))
        if i % 2:
            n.on_image(msg(t))
    want = []
    for i in range(1, 6):
        t = round(1.0 + 0.125 * i, 3)
        want.append(('scan', t, pytest.approx(10 * t)))
        if i % 2:
            want.append(('image', t, pytest.approx(10 * t)))
    assert n.core.calls == want
    assert not n.waiting


def test_scan_waits_for_its_odom():
    # 스캔이 odom 보다 먼저 오면 그 시각 odom 이 올 때까지 기다렸다가 사이 값 자세로
    n = Fake()
    n.on_odom(odom_msg(1.0, 0.0))
    n.on_scan(msg(1.05))
    n.on_scan(msg(1.15))
    assert n.core.calls == []
    n.on_odom(odom_msg(1.1, 1.0))
    assert n.core.calls == [('scan', 1.05, pytest.approx(0.5))]
    n.on_odom(odom_msg(1.2, 2.0))
    assert n.core.calls[1] == ('scan', 1.15, pytest.approx(1.5))


def test_image_takes_earlier_scans_then_its_own_pose():
    # 느린 PC: 영상이 왔을 때 odom 이 밀려 있음 -> 영상 줄이 기다리는 동안 odom·스캔이 옴
    n = Fake(period=1.0)
    n.on_odom(odom_msg(1.0, 0.0))
    for t in (1.02, 1.08, 1.18):
        n.on_scan(msg(t))  # odom 을 기다림

    def late():
        time.sleep(0.05)
        n.on_odom(odom_msg(1.2, 2.0))  # 영상 줄이 lock 을 잡고 있어 스캔은 그대로
        n.on_scan(msg(1.25))

    th = threading.Thread(target=late)
    th.start()
    n.on_image(msg(1.1))
    th.join()
    assert n.core.calls == [
        ('scan', 1.02, pytest.approx(0.2)),
        ('scan', 1.08, pytest.approx(0.8)),
        ('image', 1.1, pytest.approx(1.0)),  # 최신 odom (2.0) 이 아니라 찍힌 시각 자세
    ]
    assert n.records == [('image', 1.1)]
    n.on_odom(odom_msg(1.3, 3.0))  # 영상 뒤 = 남은 스캔을 시각 순서로
    assert [c[1] for c in n.core.calls[3:]] == [1.18, 1.25]


def test_image_gap_by_stamp():
    # 영상 간격은 받은 때가 아니라 찍힌 시각으로
    n = Fake()
    n.on_odom(odom_msg(2.0, 0.0))
    n.on_scan(msg(2.0))
    for t in (1.0, 1.1, 1.25, 1.4, 1.5):
        n.on_image(msg(t))
    assert [c[1] for c in n.core.calls if c[0] == 'image'] == [1.0, 1.25, 1.5]


def test_no_odom_after_image_uses_latest():
    # odom 이 끊기면 image_period 만 기다린 뒤 예전처럼 최신 odom
    n = Fake(period=0.1)
    n.on_odom(odom_msg(1.0, 0.0))
    n.on_odom(odom_msg(1.1, 1.0))
    t0 = time.monotonic()
    n.on_image(msg(1.5))
    assert 0.09 < time.monotonic() - t0 < 0.5
    assert n.core.calls == [('image', 1.5, pytest.approx(1.0))]


def test_unless_busy():
    n = Fake()
    with n.unless_busy() as free:
        assert free
        with n.unless_busy() as again:
            assert not again  # 영상 줄이 core 를 바꾸는 중 = 판단 주기 쉼
    assert n.lock.acquire(blocking=False)
