#!/usr/bin/env python3
"""tools/learn/slot/label_real.py - 실물 녹화 (bag) 에 선 정답을 입혀 학습 자료로 저장

역할: bag 마다 탐색 구간을 룰로 다시 돌리고 (tools/real/search_eval.run = 탐색 노드와 같은 계산), 칸 후보가
      나온 주행이면 (확정 = DONE, 확정 전에 끝남 = NONE / FAIL) 그 후보들의 평균 칸과 그 주행에서 모아 맞춘
      선으로 영상마다 정답을 만든다 (label_core). 후보가 없는 주행·읽을 수 없는 bag 은 결과만 남긴다.
출력: <out>/real/<bag 이름>.npz = gray (N, H, W uint8), hidden (bool), rule (bool, 룰 선 칸),
      label (uint8: 1 선, 0 아님, ignore), result
이어 하기: bag 하나가 끝날 때마다 저장. 같은 명령을 다시 실행하면 있는 파일은 건너뜀.
실행: cd ~/pinky_learn_ws && source install/setup.bash &&
      python3 tools/learn/slot/label_real.py ~/real_bags/2026*   (진행: bag 마다 한 줄)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import os  # 경로
import sys  # 인자

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 배열

# --- 로컬 ---------------------------------------------------------------------
from synth_data import REPO, load_cfg  # 저장소 경로 (src 경로도 넣음), 설정

sys.path.insert(0, os.path.join(REPO, 'tools/real'))
from bag_decode import load  # noqa: E402  bag 읽기
from label_core import (  # noqa: E402
    class_map,
    frame_input,
    frame_label,
    structure,
)
from pinky_wall_parking_vision.map_math import compose  # noqa: E402
from search_eval import run  # noqa: E402  탐색 다시 돌리기
from search_eval_args import parser  # noqa: E402  라이다 장착 각도 기본값


def label_bag(bag, cfg):
    """Return (result text, dict of stacks gray / hidden / rule / label) of one bag."""
    ev, tfs = load(bag)
    if not any(s == 'CRUISE' for _, s in ev['search']):
        return 'NO_SEARCH', {}
    seen, box = [], {}  # 영상마다 (지도 자세, 바닥 그림, 가림, 룰 선), 탐색 계산

    def each(core, rgb, odom):
        box['core'] = core
        pose = compose(core.map.corr, odom)
        seen.append((pose, *frame_input(core.map, rgb, core.boxes)))

    cam = os.path.join(REPO, cfg['camera_file'])
    res = run(ev, tfs, cam, False, parser().get_default('laser_yaw'), each=each)
    core = box.get('core')
    if core is None or not core.hits:  # 칸 후보가 한 번도 없음 = 정답을 만들 기준 없음
        return f'{res["result"]} 후보 0', {}
    lab = cfg['label']
    slot, size, _, _ = core.goal()
    lines = structure(core.map.lines(), slot, size, lab)
    classes = class_map(core.map, lines, slot, size, lab)
    out = {'gray': [], 'hidden': [], 'rule': [], 'label': []}
    for pose, gray, hidden, rule in seen:
        label = frame_label(core.map, classes, pose, hidden, rule, lab['ignore'])
        for k, v in zip(out, (gray, hidden, rule, label), strict=True):
            out[k].append(v)
    return f'{res["result"]} 후보 {len(core.hits)} 선 {len(lines)} 개', out


def main(bags):
    cfg = load_cfg()
    out = os.path.join(REPO, cfg['out'], 'real')
    os.makedirs(out, exist_ok=True)
    for i, bag in enumerate(bags, 1):
        bag = os.path.expanduser(bag).rstrip('/')
        path = os.path.join(out, os.path.basename(bag) + '.npz')
        head = f'[{i}/{len(bags)}] {os.path.basename(bag)}:'
        if os.path.exists(path):
            print(head, '이미 있음, 건너뜀', flush=True)
            continue
        try:
            result, d = label_bag(bag, cfg)
        except SystemExit as e:  # 읽을 수 없는 bag (odom 없음 등): 적고 다음으로
            result, d = f'SKIP ({e})', {}
        np.savez_compressed(path + '.tmp.npz', result=result, **d)
        os.replace(path + '.tmp.npz', path)  # 다 쓴 뒤 바꿈 (멈춰도 반쪽 파일 없음)
        lab, rule = np.array(d.get('label', [])), np.array(d.get('rule', []))
        line = np.mean(lab == 1) if lab.size else 0.0
        false = int(np.sum(rule & (lab == 0))) if lab.size else 0
        print(
            head,
            f'{result}, 영상 {len(lab)} 장, 선 칸 비율 {line:.4f}, '
            f'선 없는 곳의 룰 가짜 선 칸 {false}',
            flush=True,
        )


if __name__ == '__main__':
    main(sys.argv[1:])
