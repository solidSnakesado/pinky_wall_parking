"""src/pinky_wall_parking_maneuver/test/test_search_side.py - 탐색 노드가 반대편 (차로 쪽) 칸 후보를 확정에 쓰지 않는지 시험

역할: SlotSearchNode.check 에 칸 후보를 넣어, slot_side 와 다른 쪽 후보는 최근 후보 (hits) 에 들어가지 않고 확정되지
      않는지, 같은 쪽 후보만 confirm_k 개 모이면 확정되는지 확인한다 (12-04 시뮬 50 mm/s BC_A_r: 선을 잃은 뒤 반대편 칸을
      확정해 주차 실패). ROS 노드를 띄우지 않고 check 만 부름 (가짜 self). rclpy 가 없으면 건너뜀
실행: cd ~/pinky_wall_parking && python3 -m pytest -q src/pinky_wall_parking_maneuver/test/test_search_side.py
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
from types import SimpleNamespace                                                   # 가짜 노드

# --- 외부 라이브러리 ---------------------------------------------------------------
import pytest                                                                       # 건너뛰기

pytest.importorskip("rclpy")
from pinky_wall_parking_maneuver.slot_fusion import FusedSlot                       # noqa: E402  칸 후보
from pinky_wall_parking_maneuver.slot_search_node import SlotSearchNode             # noqa: E402  시험 대상

SRC = {"lane": "cam", "curb": "cam", "near": "cam", "far": "cam", "check": "cam+lidar"}


def fake(side=1, k=6):
    """Return a stand-in for the node with the attributes check() uses, and the log lines."""
    logs, phases = [], []
    log = SimpleNamespace(info=logs.append)
    node = SimpleNamespace(p={"pick": 0, "need": "cam+lidar", "confirm_k": k, "confirm_tol": 0.005, "slot_side": side},
                           hits=[], dbg_t=-1e9, phase="CRUISE", now=lambda: 0.0, get_logger=lambda: log)
    node.set_phase = lambda ph: (phases.append(ph), setattr(node, "phase", ph))
    return node, logs, phases


def slot(y, side):
    return FusedSlot(0.6, y, 0.0, 0.23, 0.12, side, dict(SRC))


def test_wrong_side_never_confirms():
    node, logs, phases = fake()
    for _ in range(8):
        SlotSearchNode.check(node, [slot(-0.081, -1)], 6, [], {"reason": "ok"})
    assert node.hits == [] and phases == [] and "wrong_side 1" in logs[0]


def test_right_side_kept_when_both_seen():
    node, _, phases = fake()
    for _ in range(6):
        SlotSearchNode.check(node, [slot(-0.081, -1), slot(-0.200, 1)], 6, [], {"reason": "ok"})
    assert all(h.side == 1 for h in node.hits) and phases == ["STOP"]
