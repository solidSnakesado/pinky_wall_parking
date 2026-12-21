#!/usr/bin/env python3
"""tools/learn/look/look_lead.py - 녹화에서 "탐색 선에 올라선 자리보다 칸 시작 선이 얼마나 앞이면 그 칸을 잡나" 재기

역할: 사용자 12-20 승인 (재서 정한 뒤 둘 다 고침). 같은 뜻의 기준이 두 곳에 따로 있음 (주행 lot_reach.join_reach =
      LineParams.near 0.10 m, 학습 환경 look.yaml approach.lead [0.12, 0.22])
      -> 시뮬 녹화로 잼. 녹화 (lot_drive/debug + ground_truth) 마다 탐색 (search_start ~ 찾음·끝) 하나씩:
      - 참 자세 = 첫 주행 기록의 지도 자세 + ground_truth 로 움직인 만큼 (시뮬 출발 자세는 정확)
      - 올라선 자리 = 탐색 시작 뒤 주행이 아는 자세 (바로 앞 기록 + 참 움직임, 화살표로 고친 것 포함) 가 처음으로
        탐색 선 (search_start goal 을 지나는 goal 방향 선) 옆 ON_LINE, 방향 ON_YAW 안에 든 순간의 참 자세 선 위
        거리 (12-20 첫 재기: 참 자세는 주행이 아는 선에서 1~3 cm 비켜 달려 참 기준으론 올라섬을 못 찾음)
      - 탐색한 줄 = 그 앞 마지막 row_pick 의 choice (평행 탐색 = 가장 가까운 평행 줄)
      - 빈 칸 = cases 파일 배치의 장면 자리가 칸 안에 듦 (칸 이름을 코드에 안 씀)
      - 칸마다 d = 칸 시작 선 (선 방향으로 가장 가까운 칸 경계) - 올라선 자리. 결과 = 잡음 (PARKED 때 참 자세가
        그 칸 안) / 놓침 (그 칸 끝을 지나도록 못 잡음) / 못 감 (탐색이 그 칸 끝까지 안 감, 셈에서 뺌)
출력: 줄마다 한 줄 + 줄 종류 (직각 / 평행) 마다 d 칸 (BIN) 별 잡음 / (잡음 + 놓침)
실행: [WSL PC] cd ~/pinky_look_ws && PYTHONNOUSERSITE=1 ~/venv/pinky_learn/bin/python \
        tools/learn/look/look_lead.py <녹화>_bag ... --cases <cases 파일> [--why]
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import argparse  # 인자
import glob  # 녹화 파일
import json  # 주행 기록
import os  # 경로
import sys  # 패키지 경로
import time  # 진행 시각

# --- 외부 라이브러리 + 이 폴더 ------------------------------------------------------
import numpy as np  # 셈
import yaml  # 장면
from look_bag import TRUTH  # 참 자세 토픽
from look_lane import DEBUG  # 주행 기록 토픽
from look_scene import REPO  # 저장소
from look_sim_data import parked_of  # 배치
from pinky_wall_parking_maneuver.lot_look import slot_boxes  # 칸 자리
from pinky_wall_parking_maneuver.lot_map import load_lot  # 지도
from pinky_wall_parking_maneuver.pose_math import compose, relative  # 자세 셈

sys.path.insert(0, os.path.join(REPO, 'tools/real'))  # 녹화 읽개
from bag_decode import odom_at  # noqa: E402  시각의 자세
from bag_msgs import dec_pose_stamped, dec_string  # noqa: E402
from bag_read import read_mcap  # noqa: E402

ON_LINE = 0.01  # 탐색 선 위로 봄: 옆 (m), 잴 때 기준 (주행 동작 아님)
ON_YAW, BIN = np.radians(3.0), 0.02  # 탐색 선 위로 봄: 방향; 표 칸 (m)
ENDS = ('PARKED', 'EXITED', 'FAIL')


def spots_of(lot_file):
    """Return the scene's parked spots [(x, y)] in parked-number order."""
    with open(lot_file) as f:
        scene = yaml.safe_load(f)['scene']
    with open(os.path.join(os.path.dirname(lot_file), scene)) as f:
        return [(p['x'], p['y']) for p in yaml.safe_load(f)['parked']]


def inside(box, pose):
    """Return True if map pose (x, y) is inside slot box (x, y, yaw, depth, width)."""
    c, s = np.cos(box[2]), np.sin(box[2])
    v = np.subtract(pose[:2], box[:2])
    return abs(v @ (c, s)) <= box[3] / 2 and abs(v @ (-s, c)) <= box[4] / 2


def nearest_row(lot, names, pose):
    """Return the row of names whose slot centers come nearest map pose."""
    d = {
        n: min(
            np.hypot(*np.subtract(b[:2], pose[:2])) for _, b in slot_boxes(lot, n, 0.0)
        )
        for n in names
    }
    return min(d, key=d.get)


def segments(lot, recs, true_at):
    """Yield (row, goal, t0, t1, parked map pose or None) per search of a drive;
    t1 = the slot found (the park drive after it is not search) or the search end.
    """
    row, cur, found = None, None, None
    for r in recs + [{'t': np.inf, 'event': 'end', 'state': 'END'}]:
        if cur and r['event'] == 'slot_found' and found is None:
            found = r['t']
        if cur and (r['event'] == 'search_start' or r['state'] in ENDS + ('END',)):
            end = true_at(r['t']) if r['state'] == 'PARKED' else None
            yield (*cur, r['t'] if found is None else found, end)
            cur, found = None, None
        if r['event'] == 'row_pick':
            row = r['decision']['choice']
        if r['state'] == 'PAR_SEARCH' and r['event'] == 'search_start':
            row = nearest_row(lot, lot.rows, r['pose'])  # row_pick 없이도 시작
        if r['event'] == 'search_start' and row:  # 평행 = 이미 탐색 선 위 (goal 없음)
            cur = (row, r.get('goal') or r['pose'], r['t'])


def measure(lot, recs, truth, free, why=False):
    """Return [(kind, row, slot, d, result)] of one drive; why = print each search."""
    have = [r for r in recs if 'pose' in r]
    rt = np.array([r['t'] for r in have])

    def at(
        t, i=0
    ):  # 첫 기록 (참) 또는 바로 앞 기록 (주행이 아는 자리) + 그 뒤 참 움직임
        r = have[i if i == 0 else max(0, int(np.searchsorted(rt, t, 'right')) - 1)]
        return compose(r['pose'], relative(odom_at(truth, r['t']), odom_at(truth, t)))

    out, ts = [], truth[:, 0]
    for row, goal, t0, t1, end in segments(lot, recs, at):
        u = np.array([np.cos(goal[2]), np.sin(goal[2])])
        tt = ts[(ts >= t0) & (ts <= min(t1, ts[-1]))]
        poses, seen = [at(t) for t in tt], [at(t, -1) for t in tt]  # 참, 주행 생각
        along = [float(u @ np.subtract(p[:2], goal[:2])) for p in poses]
        side = [abs(float(np.subtract(p[:2], goal[:2]) @ (-u[1], u[0]))) for p in seen]
        yaw = [abs(np.angle(np.exp(1j * (p[2] - goal[2])))) for p in seen]
        on = [
            a
            for a, s, y in zip(along, side, yaw, strict=True)
            if s < ON_LINE and y < ON_YAW
        ]
        if why:
            m = min(side, default=-1), np.degrees(min(yaw, default=-1))
            n = f'{row} {t0:.1f}~{t1:.1f} s n {len(poses)}'
            print(f'  search {n} side {m[0]:.3f} yaw {m[1]:.1f}', flush=True)
        if not on:
            continue
        s0, top = on[0], max(along)
        kind = 'perp' if row in lot.perp else 'parallel'
        for slot, b in slot_boxes(lot, row, goal[2]):
            c, half = float(u @ np.subtract(b[:2], goal[:2])), b[4] / 2  # 줄 방향
            if not any(inside(b, p) for p in free) or c + half <= s0:  # 찬 칸, 지난 칸
                continue
            if end is not None and inside(b, end):
                res = 'caught'
            elif top >= c + half:
                res = 'missed'
            else:
                res = 'not_reached'
            out.append((kind, row, slot, round(c - half - s0, 3), res))
    return out


def table(rows):
    """Print per kind the caught / (caught + missed) by d bin."""
    for kind in ('perp', 'parallel'):
        use = [r for r in rows if r[0] == kind and r[4] != 'not_reached']
        if use:
            print(f'\n{kind}: d (m) 칸 | 잡음 / 셈', flush=True)
        bins = [int(np.floor(r[3] / BIN)) for r in use]
        for b in sorted(set(bins)):
            ok = [r[4] == 'caught' for r, i in zip(use, bins, strict=True) if i == b]
            print(
                f'  {b * BIN:+.2f} ~ {(b + 1) * BIN:+.2f} | {sum(ok):3d} / {len(ok):3d}'
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('bags', nargs='+')
    ap.add_argument('--cases', required=True)
    ap.add_argument('--why', action='store_true')  # 탐색마다 한 줄 (원인 보기)
    ap.add_argument(
        '--lot', default=f'{REPO}/src/pinky_wall_parking_sim/config/lot_v28_map.yaml'
    )
    arg = ap.parse_args()
    lot, cases = load_lot(arg.lot, back=0.4), parked_of(arg.cases)
    spots, rows = spots_of(arg.lot), []
    for i, bag in enumerate(arg.bags):
        print(
            f'[{i + 1}/{len(arg.bags)}] {bag} 읽는 중 ({time.strftime("%X")})',
            flush=True,
        )
        case = os.path.basename(bag.rstrip('/')).rsplit('_', 2)[0]
        if case not in cases:
            print(f'{bag}: 조건 {case} 없음, 건너뜀', flush=True)
            continue
        free = [p for i, p in enumerate(spots) if i not in cases[case]]
        files = sorted(glob.glob(os.path.join(bag, '*.mcap')))
        recs, truth = [], []
        for path in files:
            for topic, _, d in read_mcap(path, {DEBUG, TRUTH}):
                if topic == DEBUG:
                    recs.append(json.loads(dec_string(d)))
                else:
                    t, p = dec_pose_stamped(d)
                    truth.append([t, *p])
        got = (
            measure(lot, recs, np.array(truth), free, arg.why) if recs and truth else []
        )
        for g in got:
            print(
                f'{bag.split("runs/")[-1]:40s} {g[0]:8s} {g[1]:3s} {g[2]:3s} '
                f'd {g[3]:+.3f} {g[4]}',
                flush=True,
            )
        rows += got
    table(rows)


if __name__ == '__main__':
    main()
