"""src/pinky_wall_parking_maneuver/test/test_neighbor_object.py - 이웃 칸 물체를 모양과 관계없이 이웃으로 보는지 시험

역할: neighbor_boxes / object_box 가 이웃 칸의 라이다 물체 격자 (종이 블럭, 상자처럼 원통이 아닌 것) 를 이웃 상자로 만들고,
      그 상자를 넣은 칸 경로가 물체와 닿지 않는지 확인한다.
방법: 230 x 130 칸 (실물 판), 라이다는 차선 쪽에서 보므로 물체의 차선 쪽 면 + 우리 칸 쪽 면 일부만 격자로 줌 (10 mm)
      - 네모 물체 (100 x 100 mm) 가 뒤 칸에 있으면 물체 상자 1 개, 방향 = 칸 방향, 연석 선까지 덮음, 메모 "object"
      - 원통 (핑키) 이 있으면 지금처럼 핑키 상자 (원통이 먼저)
      - 차선 쪽 (칸 띠 밖) 점, 격자 1 개 (잡음) 는 이웃이 아님
      - 우리 칸으로 5 mm 들어온 물체는 gap < 0 이고 상자가 그만큼 우리 칸 안에 있음
      - 앞뒤 칸에 물체 상자를 넣고 칸 안 경로를 짜면 경로의 차체가 물체 상자 (여유 0) 와 겹치지 않음 (전진·후진 진입)
실행: cd ~/pinky_wall_parking/src/pinky_wall_parking_maneuver && python3 -m pytest -q test/test_neighbor_object.py
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import math                                                                         # 각도

# --- 이 패키지 ---------------------------------------------------------------------
from pinky_wall_parking_maneuver.car_path import CarParams                          # 차량 파라미터
from pinky_wall_parking_maneuver.obstacles import ObsParams                         # 장애물 파라미터
from pinky_wall_parking_maneuver.obstacles import Obstacles                         # 장애물 묶음
from pinky_wall_parking_maneuver.obstacles import pose_collides                     # 자세 충돌
from pinky_wall_parking_maneuver.slot_parallel import neighbor_boxes                # 시험 대상
from pinky_wall_parking_maneuver.slot_parallel import object_box                    # 시험 대상
from pinky_wall_parking_maneuver.slot_parallel import plan_inside                   # 칸 안 경로
from pinky_wall_parking_maneuver.slot_parallel import Slot                          # 칸
from pinky_wall_parking_maneuver.slot_parallel import SlotParams                    # 칸 파라미터

CAR, OP = CarParams(), ObsParams()                                                  # 기본 파라미터
SP      = SlotParams(length=0.230, width=0.130, keep_lines=True, line_margin=0.006)  # 실물 판 칸
SLOT    = Slot(0.775, -0.202, math.radians(3.0), 1)                                 # 조금 기운 칸


def block(cx, half=0.05, lane_y=0.05):
    """Return world cells (10 mm) the lidar sees of a square block centered at slot-frame x cx (lane face + inner end).

    The inner end is the face toward our slot (the one the lidar sees at an angle from the lane).
    """
    xs = [cx - half + 0.005 + 0.01 * k for k in range(int(2 * half / 0.01))]        # 차선 쪽 면
    inner = cx + half if cx < 0 else cx - half                                      # 우리 칸 쪽 면
    pts = [(x, lane_y) for x in xs] + [(inner, lane_y - 0.01 * k) for k in range(1, 4)]
    return [SLOT.to_world((x, y, 0.0))[:2] for x, y in pts]


def test_square_block_is_a_neighbor():
    occ = block(-0.230)                                                             # 뒤 칸 가운데
    boxes, notes = neighbor_boxes([], SLOT, SP, OP, 0.08, occ)
    assert len(boxes) == 1 and math.isclose(boxes[0].yaw, SLOT.yaw)
    assert notes[0].endswith("mm from line") and "object" in notes[0] and "no neighbor" in notes[1]
    box, cells, gap = object_box(occ, SLOT, -SP.length, SP)
    x, y, _ = SLOT.to_slot((box.cx, box.cy, 0.0))
    assert math.isclose(x + box.hl, -0.230 + 0.05 + 0.005, abs_tol=1e-9)           # 우리 칸 쪽 끝 = 물체 면 + 반 격자
    assert math.isclose(y - box.hw, -SP.width / 2, abs_tol=1e-9)                    # 연석 선까지
    assert math.isclose(y + box.hw, 0.055, abs_tol=1e-9)                            # 차선 쪽 면 + 반 격자
    assert cells == 13 and math.isclose(gap, 0.230 - 0.05 - 0.005 - 0.115, abs_tol=1e-9)


def test_puck_first_and_noise_or_lane_points_are_not_neighbors():
    puck = SLOT.to_world((0.230, 0.0, 0.0))[:2]                                     # 앞 칸 핑키 원통
    boxes, notes = neighbor_boxes([puck], SLOT, SP, OP, 0.08, block(0.230))
    assert len(boxes) == 1 and "neighbor 0.0 mm away" in notes[1] and "no neighbor" in notes[0]
    lane = [SLOT.to_world((-0.23 + 0.01 * k, 0.09, 0.0))[:2] for k in range(5)]     # 차선 위 (칸 띠 밖)
    lone = [SLOT.to_world((0.25, 0.0, 0.0))[:2]]                                    # 격자 1 개
    boxes, notes = neighbor_boxes([], SLOT, SP, OP, 0.08, lane + lone)
    assert boxes == [] and all("no neighbor" in n for n in notes)


def test_object_poking_into_our_slot():
    occ = [SLOT.to_world((0.115 - 0.005 + 0.01 * k, 0.04, 0.0))[:2] for k in range(5)]  # 앞 칸 물체가 5 mm 들어옴
    box, cells, gap = object_box(occ, SLOT, SP.length, SP)
    x, _, _ = SLOT.to_slot((box.cx, box.cy, 0.0))
    assert cells == 5 and math.isclose(gap, -0.010, abs_tol=1e-9) and x - box.hl < 0.115


def test_path_keeps_off_the_blocks():
    nbs, _ = neighbor_boxes([], SLOT, SP, OP, 0.08, block(-0.230) + block(0.230))
    assert len(nbs) == 2
    obs = Obstacles(boxes=nbs)
    for gear in (1, -1):
        moves = plan_inside(SLOT, nbs, OP, SlotParams(**{**SP.__dict__, "entry_gear": gear}))
        assert moves, gear
        assert not any(pose_collides(tuple(q), obs, ObsParams(margin=0.0)) for p, _ in moves for q in p)
