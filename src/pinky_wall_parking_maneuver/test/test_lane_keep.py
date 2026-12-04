"""src/pinky_wall_parking_maneuver/test/test_lane_keep.py - lane_keep (선 기준 주행) 단위 시험

역할: 탐색 주행이 차선 쪽 선과 나란히, 목표 옆 거리 (차체 반폭 + 회전 때 모서리 + 여유 = 약 79 mm) 로 모이는지 확인한다.
방법: 장면 (차선 쪽 선 y -0.140, x 0.255 ~ 0.945) 을 지도 좌표로 돌리고 옮겨 (20 deg + (0.3, -0.1)) 선을 (theta, d, s0, s1) 로
      직접 만든다. 로봇 = 단륜차 (dt 0.05 s, 오차 없음), 속도 0.03 m/s, 영상 = 4 주기마다 선 갱신 (0.2 s)
      - 선을 보기 전: 출발 방향 유지 (기존 탐색과 같은 w = -k_yaw x 방향)
      - 선 중심에서 70-160 mm, 선 쪽 / 반대쪽 10 deg 로 출발: 0.9 m (탐색 거리 시험값) 안에 옆 거리 목표 +- 2 mm, 방향 0.5 deg 안.
        도는 동안 선과의 각도는 lane_deg (15 deg) 안 (넘으면 frame 이 선을 못 고름), 차체가 선 중심을 넘지 않음
      - 칸이 왼쪽에 있어도 (선이 로봇 왼쪽) 같은 옆 거리로 모임
      - 차량 조건: 늘 |w| <= v / R
실행: cd ~/pinky_wall_parking && python3 -m pytest -q src/pinky_wall_parking_maneuver/test/test_lane_keep.py
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math                                                                         # 각도

# --- 외부 라이브러리 ---------------------------------------------------------------
import pytest                                                                       # 출발 자세별 시험

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.car_path import CarParams                          # 회전 반경
from pinky_wall_parking_maneuver.lane_keep import LaneKeep                          # 시험 대상
from pinky_wall_parking_maneuver.obstacles import ObsParams                         # 차체 반폭

ROT, OFF = math.radians(20), (0.3, -0.1)                                            # 장면 -> 지도
V, K_YAW, DT = 0.03, 1.5, 0.05                                                      # 탐색 속도, 방향 이득, 주기
LANE_Y, BODY_W = -0.140, ObsParams().body_w                                         # 차선 쪽 선 y (장면), 차체 반폭


def to_map(p):
    c, s = math.cos(ROT), math.sin(ROT)
    return (OFF[0] + c * p[0] - s * p[1], OFF[1] + s * p[0] + c * p[1])


def to_scene(q):
    c, s, x, y = math.cos(ROT), math.sin(ROT), q[0] - OFF[0], q[1] - OFF[1]
    return (c * x + s * y, -s * x + c * y, q[2] - ROT)


def seg(a, b):
    """Return the (theta, d, s0, s1) map line of scene segment a-b."""
    a, b = to_map(a), to_map(b)
    th = math.atan2(b[1] - a[1], b[0] - a[0]) % math.pi
    e, n = (math.cos(th), math.sin(th)), (-math.sin(th), math.cos(th))
    sa, sb = sorted((a[0] * e[0] + a[1] * e[1], b[0] * e[0] + b[1] * e[1]))
    return th, a[0] * n[0] + a[1] * n[1], sa, sb


def drive(y0, yaw0_deg, lane_y=LANE_Y, dist=0.9):
    """Drive from scene (0.255, y0, yaw0); return (keep, scene poses, w list)."""
    keep, poses, ws = LaneKeep(V, K_YAW), [], []
    x, y = to_map((0.255, y0))
    th = ROT + math.radians(yaw0_deg)
    line = [seg((0.255, lane_y), (0.945, lane_y))]
    for k in range(int(dist / V / DT)):
        if k % 4 == 0:
            keep.update(line, (x, y, th))
        w = keep.turn((x, y, th))
        x, y, th = x + V * DT * math.cos(th), y + V * DT * math.sin(th), th + w * DT
        poses.append(to_scene((x, y, th)))
        ws.append(w)
    return keep, poses, ws


def test_heading_hold_before_line():
    keep = LaneKeep(V, K_YAW)
    assert keep.turn((0.0, 0.0, math.radians(2.0))) == pytest.approx(-K_YAW * math.radians(2.0))
    assert not keep.update([], (0.0, 0.0, 0.0)) and keep.line is None               # 선이 없으면 그대로


@pytest.mark.parametrize("gap_mm", [70, 90, 110, 140, 160])
@pytest.mark.parametrize("yaw_deg", [-10.0, 0.0, 10.0])
def test_converges_to_offset(gap_mm, yaw_deg):
    keep, poses, ws = drive(LANE_Y + gap_mm / 1000, yaw_deg)
    offset = keep.offset * 1000
    assert 78.0 < offset < 80.0                                                     # 로봇 값에서 계산 (약 79 mm)
    x, y, yaw = poses[-1]
    assert abs((y - LANE_Y) * 1000 - offset) < 2.0 and abs(math.degrees(yaw)) < 0.5
    assert max(abs(math.degrees(p[2])) for p in poses) <= max(abs(yaw_deg), 15.0) + 1e-6
    assert min(p[1] - LANE_Y for p in poses) > BODY_W                               # 차체가 선 중심을 넘지 않음
    assert max(abs(w) for w in ws) <= V / CarParams().turn_radius + 1e-12           # 차량 조건


def test_lane_on_left():
    keep, poses, _ = drive(0.0, 0.0, lane_y=0.110)                                  # 선이 로봇 왼쪽 110 mm
    assert abs((0.110 - poses[-1][1]) * 1000 - keep.offset * 1000) < 2.0


def test_log_text():
    keep = LaneKeep(V, K_YAW)
    pose = to_map((0.255, 0.0)) + (ROT,)
    assert keep.update([seg((0.255, LANE_Y), (0.945, LANE_Y))], pose)               # 처음 고른 선 = True
    assert not keep.update([seg((0.255, LANE_Y), (0.945, LANE_Y))], pose)
    assert keep.text(pose) == "lane keep: line 140.0 mm, +0.0 deg, target 79 mm"
