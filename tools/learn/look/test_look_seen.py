"""tools/learn/look/test_look_seen.py - 그림에 든 줄 선 세기 (look_seen) 시험

역할: v28 위 차로 틀에서 지도 줄 선 칸이 왼쪽 (N) 과 오른쪽 (평행) 에 다 있고, 아래 차로 틀도 양쪽 (M, P),
      영상을 넣기 전에는 본 칸 0, 넣은 뒤에는 0 보다 큰지 확인. 줄 끝 (row_end): 아래 차로는 P·M 끝 1.47 m
      (preset 1.45 보다 멂, 12-18 try3 무응답 원인), 위 차로는 preset 안.
실행: cd ~/pinky_wall_parking && python3 -m pytest -q tools/learn/look/test_look_seen.py
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 영상
from look_floor import Floor  # 그림
from look_lane import lane_frame  # 차로 틀
from look_scene import REPO, load_cfg  # 설정
from look_seen import row_cells, row_end, seen  # 시험 대상
from look_view import View  # 시야

CFG = load_cfg()
LOT = f'{REPO}/src/pinky_wall_parking_sim/config/lot_v28_map.yaml'
NEAR = CFG['row']['entrance'][0]


def cells(lane, preset):
    floor = Floor(View('', CFG['grid']), CFG['presets'][preset]['length'], CFG)
    return floor, row_cells(floor, LOT, lane_frame(LOT, lane), NEAR)


def test_both_lanes_have_row_lines_on_both_sides():
    for lane, preset in (('ENTER', 'v28_upper'), ('TO_EXIT', 'v28_lower')):
        _, c = cells(lane, preset)
        assert all(c[s] is not None and len(c[s][0]) > 50 for s in (1, -1))


def test_seen_counts_only_cells_the_camera_covered():
    floor, c = cells('ENTER', 'v28_upper')
    assert seen(floor, c)[1][0] == 0 and seen(floor, c)[-1][0] == 0
    img = np.full((480, 640), 200, np.uint8)
    for x in np.arange(0.0, 0.6, 0.05):
        floor.see(img, (x, 0.0, 0.0))
    s = seen(floor, c)
    assert s[1][0] > 0 and s[-1][0] > 0 and s[1][1] == 200.0


def test_the_row_end_of_the_lower_lane_is_past_its_preset_length():
    side = CFG['grid']['side']
    low = row_end(LOT, lane_frame(LOT, 'TO_EXIT'), NEAR, side)
    up = row_end(LOT, lane_frame(LOT, 'ENTER'), NEAR, side)
    assert abs(low - 1.47) < 1e-6 and low > CFG['presets']['v28_lower']['length']
    assert up <= CFG['presets']['v28_upper']['length']
