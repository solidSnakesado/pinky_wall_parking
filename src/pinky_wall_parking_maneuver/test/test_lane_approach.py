"""src/pinky_wall_parking_maneuver/test/test_lane_approach.py - 선 보기 전 칸 쪽으로 다가가기 (LaneKeep set_row 등) 시험

역할: 12-07 실물 실패 (B·C 이웃 -> A, 출발이 선에서 멀고 앞이 바깥으로 벌어짐 -> 출발 방향 유지로 멀어지며 칸 A 를 못 봄)
      를 막는 동작 확인. 로봇 = 단륜차 (dt 0.05 s, 오차 없음), 0.03 m/s, 출발 기준 좌표 (칸 = 오른쪽, side 1).
      - side 0 (기본) 이면 예전처럼 출발 방향 유지
      - 이웃 줄이 없으면 칸 쪽으로 approach_deg 기운 방향으로 모임
      - 이웃 핑키 2 대 (칸 쪽) 가 보이면 그 줄과 나란히, 차선 추정 (줄에서 로봇 쪽 칸 반폭) 에서 offset 거리로 모임
        (다가가는 각은 선 기준 주행과 같은 lane_deg 절반 7.5 deg 한도 -> 옆 161 mm 는 약 1.3 m 걸림)
        (줄이 출발 방향과 -9.5 deg 기운 실물 장면 포함)
      - 이웃이 하나뿐 / 반대쪽 / 너무 멀면 줄 없음. 차선을 보면 차선이 이웃 줄보다 먼저
실행: cd ~/pinky_wall_parking/src/pinky_wall_parking_maneuver && python3 -m pytest -q test/test_lane_approach.py
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math                                                                         # 각도

# --- 외부 라이브러리 ---------------------------------------------------------------
import pytest                                                                       # 근사 비교

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.fusion_params import FusionParams                  # 칸 폭
from pinky_wall_parking_maneuver.lane_keep import LaneKeep                          # 시험 대상

V, K_YAW, DT, W2 = 0.03, 1.5, 0.05, FusionParams().width / 2                       # 속도, 이득, 주기, 칸 반폭


def drive(keep, dist=0.9, pose=(0.0, 0.0, 0.0)):
    """Drive a unicycle with keep.turn for dist (m); return the final pose."""
    x, y, th = pose
    for _ in range(int(dist / V / DT)):
        w = keep.turn((x, y, th))
        x, y, th = x + V * DT * math.cos(th), y + V * DT * math.sin(th), th + w * DT
    return x, y, th


def test_default_holds_start_heading():
    keep = LaneKeep(V, K_YAW)
    assert keep.turn((0.0, 0.0, 0.0)) == 0.0 and not keep.set_row([(0.5, -0.3), (0.8, -0.3)])


def test_tilts_toward_slot_without_row():
    keep = LaneKeep(V, K_YAW, side=1, approach_deg=10.0)
    assert keep.turn((0.0, 0.0, 0.0)) == pytest.approx(-K_YAW * math.radians(10.0))   # 오른쪽 (칸 쪽) 으로
    assert math.degrees(drive(keep, 0.3)[2]) == pytest.approx(-10.0, abs=0.5)
    left = LaneKeep(V, K_YAW, side=-1, approach_deg=10.0)
    assert left.turn((0.0, 0.0, 0.0)) > 0.0                                         # 칸이 왼쪽이면 왼쪽으로


def test_follows_neighbor_row():
    keep = LaneKeep(V, K_YAW, side=1, approach_deg=10.0)
    assert keep.set_row([(0.85, -0.30), (1.08, -0.30)])
    x, y, th = drive(keep, 1.6)                                                     # 옆 161 mm 를 7.5 deg 한도로 다가감
    assert y == pytest.approx(-(0.30 - W2 - keep.offset), abs=0.004) and abs(math.degrees(th)) < 1.0


def test_follows_tilted_row_like_real_failure():
    keep = LaneKeep(V, K_YAW, side=1, approach_deg=10.0)
    cars = [(0.849, -0.275), (1.076, -0.313)]                                       # 12-07 실물 로그의 핑키 B, C
    assert keep.set_row(cars)
    yaw = keep.row[0]
    x, y, th = drive(keep, 0.6)
    row_y = -0.275 + math.tan(yaw) * (x - 0.849)                                    # 그 x 에서 이웃 줄
    gap = (y - row_y) * math.cos(yaw)                                               # 줄까지 옆 거리
    assert gap == pytest.approx(W2 + keep.offset, abs=0.006)
    assert math.degrees(th - yaw) == pytest.approx(0.0, abs=1.5)


@pytest.mark.parametrize("cars", [[(0.85, -0.30)], [(0.85, 0.30), (1.08, 0.30)], [(0.85, -0.9), (1.08, -0.9)],
                                  [(0.85, -0.30), (0.88, -0.31)]])
def test_no_row(cars):
    assert not LaneKeep(V, K_YAW, side=1, approach_deg=10.0).set_row(cars)        # 하나, 반대쪽, 너무 멂, 너무 가까움


def test_lane_line_wins_over_row():
    keep = LaneKeep(V, K_YAW, side=1, approach_deg=10.0)
    keep.set_row([(0.85, -0.40), (1.08, -0.40)])
    keep.update([(0.0, -0.140, 0.2, 1.0)], (0.0, 0.0, 0.0))                         # 차선 y -0.140
    x, y, th = drive(keep)
    assert y == pytest.approx(-(0.140 - keep.offset), abs=0.004)


def test_tilt_stops_at_side_limit():
    keep = LaneKeep(V, K_YAW, side=1, approach_deg=10.0, approach_max=0.15)         # 선도 이웃도 안 보임
    x, y, th = drive(keep, dist=2.0)
    assert -0.17 < y < -0.14 and abs(math.degrees(th)) < 1.0                        # 옆 0.15 m 에서 출발 방향으로
