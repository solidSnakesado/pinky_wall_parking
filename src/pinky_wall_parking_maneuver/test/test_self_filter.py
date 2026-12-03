"""src/pinky_wall_parking_maneuver/test/test_self_filter.py - 안전 정지의 자기 몸 구분 시험 (self_filter.SelfFilter)

역할: 라이다에 잡힌 자기 부품 (들린 앞판) 을 장애물로 보지 않고 "가려짐" 으로 알려 일시 정지하는지, 풀리면 이어 가는지,
      차체에 닿는 바깥 물체로는 멈추는지 확인한다.
방법: 실물 1호기 값 (라이다 장착 x -17 mm, yaw 180 - 2.2 deg, 0.5 deg 간격 720 빔, 근거리 보정표) 으로 스캔을 만든다
      - 들린 앞판: 스캔 각 140~163 deg 에 36~63 mm (12-03 측정). 대부분 근거리 한도 (60 mm) 안, 일부는 60 mm 이상.
        로봇이 움직여도 닿음 판정 없음 (이전 판정 = 차체 사각형 + 여유 안의 점 으로는 같은 스캔이 정지였음)
      - 판정: 앞판이 들리면 바로 wait + "PAUSE ... (앞 오른쪽 방향)" 한 번, 그 뒤 말 없이 wait.
        앞판이 내려가고 hold (1 초) + resume (2 초) 가 지나면 go + "RESUME" 한 번
      - 기다리는 동안 손이 차체 가까이 있으면 (닿는 점) 멈춤이 아니라 계속 기다림, 손이 떠난 뒤 resume 초 뒤 재개
      - 기다리는 동안 로봇이 8 mm 밀리면 stop + "FAIL moved while paused"
      - 바깥 물체: 가려지지 않았을 때 차체 앞 끝에서 outer (3 mm) 안이면 닿음 / stop, 12 mm 넘게 떨어져 있으면 아님
        (실물 보정표 / 시뮬 = 보정표 없음 둘 다)
      - 앞판이 내려간 뒤에는 그 방향의 물체를 다시 봄
실행: cd ~/pinky_wall_parking/src/pinky_wall_parking_maneuver && python3 -m pytest -q test/test_self_filter.py
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math                                                                         # 각도
from types import SimpleNamespace                                                   # LaserScan 대신

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np                                                                  # 배열

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.obstacles import ObsParams                         # 차체 치수
from pinky_wall_parking_maneuver.obstacles import points_in_obb                     # 이전 판정
from pinky_wall_parking_maneuver.obstacles import robot_obb                         # 이전 판정
from pinky_wall_parking_maneuver.self_filter import SelfFilter                      # 시험 대상

OP    = ObsParams()
LIDAR = (-0.017, 0.0, math.pi + math.radians(-2.2))                                 # 1호기 라이다 장착 (base_footprint)
NEAR  = (0.060, [(0.065, 0.0095), (0.075, 0.0085), (0.085, 0.0034), (0.095, 0.0034), (0.105, 0.0)])
ANG   = np.radians(np.arange(-180.0, 180.0, 0.5))                                   # 스캔 각 (720 빔)
OUTER = 0.003                                                                       # 안전 정지 여유 (stop_margin)


def raw_of(dist, near):
    """Return what the lidar reads for a true distance (near = correction table: reading - bias = distance)."""
    if near is None:
        return dist
    r_tab, d_tab = np.array(near[1]).T
    raw = dist                                                                      # 읽은 값 - 보정 = 실제 거리가 되는 값 (되풀이)
    for _ in range(20):
        raw = dist + float(np.interp(raw, r_tab, d_tab, left=d_tab[0], right=0.0))
    return raw


def scan(parts=(), points=(), pose=(0.0, 0.0, 0.0), near=NEAR):
    """Return a scan: parts = [(angle deg, reading m)] fixed to the robot, points = world points seen from pose."""
    r = np.full(len(ANG), np.inf)
    for deg, rng in parts:
        r[int(round((deg + 180.0) / 0.5))] = rng
    c, s = math.cos(pose[2]), math.sin(pose[2])
    lx, ly, la = pose[0] + c * LIDAR[0] - s * LIDAR[1], pose[1] + s * LIDAR[0] + c * LIDAR[1], pose[2] + LIDAR[2]
    for x, y in points:
        beam = math.degrees(math.remainder(math.atan2(y - ly, x - lx) - la, 2 * math.pi))
        k    = int(round((beam + 180.0) / 0.5)) % len(ANG)
        r[k] = min(r[k], raw_of(math.hypot(x - lx, y - ly), near))                  # 더 가까운 것이 가림
    lim = {"range_min": 0.05, "range_max": 16.0}
    return SimpleNamespace(ranges=r, angle_min=ANG[0], angle_increment=math.radians(0.5), **lim)


def raised_panel(k):
    """Return the raised front panel as [(angle deg, range m)]; every third scan its edge reads past the 60 mm cut."""
    far = 0.004 * (k % 3 == 0)                                                      # 가끔 더 멀게 읽힘
    return [(deg, 0.058 + far + 0.001 * (k % 2)) for deg in (140.0, 140.5, 141.0)] + \
           [(deg, 0.046 + 0.023 * (k % 7 == 0)) for deg in np.arange(152.0, 159.0, 0.5)] + \
           [(deg, 0.038) for deg in np.arange(159.5, 163.5, 0.5)]


def old_stop(sc, pose):
    """Return the previous decision: any usable point inside the body box + margin."""
    r  = np.asarray(sc.ranges)
    ok = np.isfinite(r) & (r >= NEAR[0])
    r_tab, d_tab = np.array(NEAR[1]).T
    r  = r - np.interp(r, r_tab, d_tab, left=d_tab[0], right=0.0)
    a  = pose[2] + LIDAR[2] + ANG
    c, s = math.cos(pose[2]), math.sin(pose[2])
    lx, ly = pose[0] + c * LIDAR[0], pose[1] + s * LIDAR[0]
    pts = np.column_stack([lx + r[ok] * np.cos(a[ok]), ly + r[ok] * np.sin(a[ok])])
    return points_in_obb(robot_obb(pose, OP, OUTER), pts)


def test_raised_panel_is_not_an_obstacle():
    guard, olds = SelfFilter(OP, OUTER, NEAR), 0
    for k in range(60):                                                             # 6 초, 0.04 m/s 로 돌며 전진
        pose = (0.004 * k, 0.001 * k, 0.01 * k)
        sc   = scan(raised_panel(k), pose=pose)
        olds += old_stop(sc, pose)
        assert not guard.touching(pose, guard.update(sc, LIDAR, pose, 0.1 * k)), k
    assert olds >= 10                                                               # 이전 판정은 같은 스캔에서 멈춤
    lo, hi = guard.blocked(5.9)                                                     # 가려진 방향 (정면 0, 왼쪽 +)
    assert -45.0 < lo < -38.0 and -22.0 < hi < -15.0                                # 앞 오른쪽


def run(guard, steps):
    """Feed [(time, panel raised, world points, pose)] and return the verdicts [(kind, say)]."""
    out = []
    for k, (now, raised, points, pose) in enumerate(steps):
        pts = guard.update(scan(raised_panel(k) if raised else (), points, pose), LIDAR, pose, now)
        out.append(guard.verdict(pose, pts, now))
    return out


def test_pause_while_the_panel_is_raised_then_resume():
    guard, here = SelfFilter(OP, OUTER, NEAR), (0.3, 0.1, 0.5)
    t = [0.1 * k for k in range(60)]
    got = run(guard, [(now, 1.0 <= now < 2.0, (), here) for now in t])
    assert all(v == ("go", None) for v in got[:10])                                 # 앞판 정상: 주행
    assert got[10][0] == "wait" and got[10][1].startswith("PAUSE lidar blocked by own part (-4")
    assert all(v == ("wait", None) for v in got[11:47])                             # 들린 1 초 + hold + resume 동안 말 없이 기다림
    assert ("go", "RESUME") in got[47:52]                                           # 풀린 뒤 3 초쯤 재개
    assert got[-1] == ("go", None) and guard.paused is None                         # 그 뒤 정상 주행


def test_hand_near_the_body_keeps_waiting_and_moving_the_robot_fails():
    guard, here = SelfFilter(OP, OUTER, NEAR), (0.0, 0.0, 0.0)
    hand = [(0.0445, y) for y in (0.000, 0.005, 0.010)]                             # 앞 끝에서 2.5 mm (판을 누르는 손)
    steps = [(0.1 * k, k < 10, hand if 10 <= k < 40 else (), here) for k in range(70)]
    got = run(guard, steps)
    assert all(v[0] == "wait" for v in got[:57])                                    # 손이 떠난 (4.0 초) 뒤 resume 2 초까지 기다림
    assert ("go", "RESUME") in got[57:62]                                           # 닿는 점이 있었어도 멈춤 (stop) 은 아님
    guard = SelfFilter(OP, OUTER, NEAR)
    got = run(guard, [(0.1 * k, k < 10, (), (0.0008 * max(0, k - 10), 0.0, 0.0)) for k in range(25)])
    assert got[-1] == ("stop", "FAIL moved while paused")                           # 기다리는 동안 8 mm 넘게 밀림
    assert all(v[0] == "wait" for v in got[:16])                                    # 5 mm 까지는 기다림


def test_obstacle_at_the_body_edge_stops_the_robot():
    for near in (NEAR, None):                                                       # 실물 보정표 / 시뮬
        guard, wall = SelfFilter(OP, OUTER, near), [(0.200, y) for y in np.arange(-0.03, 0.031, 0.005)]
        hits, gaps = [], []                                                         # 판정, 앞 끝 ~ 벽 거리
        for k in range(45):                                                         # 앞 끝 (축 앞 42 mm) 이 벽에 다가가 닿음
            pose = (0.118 + 0.001 * k, 0.0, 0.0)
            pts  = guard.update(scan(points=wall, pose=pose, near=near), LIDAR, pose, 0.1 * k)
            hits.append(guard.touching(pose, pts))
            gaps.append(0.200 - (pose[0] + 0.042))
        assert not any(h for h, g in zip(hits, gaps) if g > 0.012), near            # 12 mm 넘게 떨어져 있으면 아님
        close = [h for h, g in zip(hits, gaps) if -0.0025 <= g <= 0.0025]           # 닿기 직전 ~ 닿은 직후
        assert len(close) >= 5 and all(close), near                                 # 반드시 멈춤


def test_hidden_beams_are_used_again_after_the_panel_goes_down():
    guard, pose = SelfFilter(OP, OUTER, NEAR), (0.0, 0.0, 0.0)
    block = [(0.0445, -0.030)]                                                      # 앞 끝에서 2.5 mm, 판이 가리던 방향 (앞 오른쪽)
    for k in range(10):
        pts = guard.update(scan(raised_panel(k), block, pose), LIDAR, pose, 0.1 * k)
    assert not guard.touching(pose, pts)                                            # 판이 들려 있는 동안: 그 방향은 가려짐
    pts = guard.update(scan(points=block, pose=pose), LIDAR, pose, 1.2)
    assert not guard.touching(pose, pts)                                            # 판이 내려간 직후 (hold 안)
    pts = guard.update(scan(points=block, pose=pose), LIDAR, pose, 2.2)
    assert guard.touching(pose, pts)                                                # hold 뒤: 다시 봄
