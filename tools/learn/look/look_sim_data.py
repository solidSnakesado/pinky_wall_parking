r"""tools/learn/look/look_sim_data.py - 시뮬 주행 녹화로 모델 학습 자료 (시뮬 그림 + 정답) 만들기

역할: 사용자 12-19 승인 (시뮬 그림을 학습에 섞기). 합성 그림만으로 배운 모델은 시뮬 그림에서
      다른 판단을 함 (12-19 try8: 같은 상황 합성 그림 = 후진 1.0, 시뮬 그림 = 직진 0.72,
      한 장씩 바꿔서는 안 뒤집힘). 녹화 (tools/sim/cases/lot_center_rec.sh: 카메라 + 라이다 +
      ground_truth + lot_drive/debug) 마다
      - 그림: 모델 노드와 같은 규칙 (look_ask.LaneAsk) 으로 차로마다 쌓고, 노드가 물을 때마다
        모델 입력을 남김 (규칙 주행이면 줄로 가기 전까지, 모델 주행이면 고른 줄 끝·후진 뒤도)
      - 차로 자세: 그 시각 바로 앞 주행 기록의 지도 자세 (주행이 아는 자세, 화살표로 고친 것
        포함) + 그 뒤 ground_truth 로 움직인 만큼
      - 정답: 같은 배치 (조건 이름의 parked, cases 파일) 를 합성 환경 (look_env, preset
        v28_upper / v28_lower) 에 복제하고, 녹화 로봇과 같은 자리를 따라가며 보게 한 뒤 정답
        판단 (look_oracle.oracle) 의 움직임 (빈 칸 = 배치의 참값, 본 선 = 복제 환경이 같은
        자리·방향에서 본 것; 옆을 보고 선 자리 (U 턴 마지막 구간) = 돌아 들어오는 자리, 본 쪽 = 제자리 보기 기록;
        라이다 = 녹화 스캔 그대로 = 모델 그림과 같음 (12-20 r07: 복제 환경엔 라이다가 없고, 무작위 벽이 카메라를 가림
        -> 둘레의 무작위 물체는 빼고, 찬 칸 물체는 이 배치로 다시 놓음)
      - 칸 번호 (parked 순서) -> 차로 쪽·순서 = 장면 parked 자리를 차로 좌표로 옮겨 쪽마다 앞뒤
출력: <out>/<녹화 이름>.npz = map (N, 3, 96, 200) uint8, vec (N, 6), a (N,), pose (N, 3)
실행: [WSL PC] cd ~/pinky_look_ws && PYTHONNOUSERSITE=1 ~/venv/pinky_learn/bin/python \
        tools/learn/look/look_sim_data.py runs/center_rec/*_bag
      --cases tools/sim/cases/lot_center.sh (배치), --out runs/learn/look/simdata,
      --camera '' (시뮬)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import argparse  # 인자
import glob  # 녹화 파일
import json  # 주행 기록
import os  # 경로
import re  # cases 파일 읽기
import sys  # 패키지 경로

# --- 외부 라이브러리 + 이 폴더 ------------------------------------------------------
import numpy as np  # 배열
import yaml  # 장면
from look_ask import LANES, LaneAsk  # 그림 쌓기, 물을 때
from look_bag import IMAGE, TF, TRUTH, gray, points  # 녹화 토픽, 영상, 스캔 점
from look_env import ACTS, N_ACT, LookEnv  # 복제 환경, 행동 이름·수
from look_lane import DEBUG, lane_frame  # 주행 기록, 차로 좌표
from look_oracle import oracle  # 정답 판단
from look_scene import REPO, load_cfg, objects  # 설정, 찬 칸 물체
from look_view import Mosaic, View  # 바닥 그림, 카메라 시야
from pinky_wall_parking_maneuver.pose_math import compose, relative  # 자세 셈

sys.path.insert(0, os.path.join(REPO, 'tools/real'))  # 녹화 읽개
from bag_decode import mount, odom_at  # noqa: E402  라이다 자리, 시각의 자세
from bag_msgs import (  # noqa: E402
    dec_pose_stamped,
    dec_raw_image,
    dec_scan,
    dec_string,
    dec_tf,
)
from bag_read import read_mcap  # noqa: E402

PRESETS = {'ENTER': 'v28_upper', 'TO_EXIT': 'v28_lower'}


def parked_of(cases_file):
    """Return {case name: set of parked slot numbers} from a sim cases file."""
    out = {}
    for name, arg in re.findall(
        r'"(\w+)\s[^"]*parked:=\$\(([^)]*)\)', open(cases_file).read()
    ):
        free = arg.split()[1:] if arg.startswith('free') else []
        out[name] = set(range(24)) - {int(v) for v in free}
    return out


def slot_order(lot_file, state, gap):
    """Return {1 left, -1 right: [parked numbers in lane order]} of the scene slots
    of the nearest row on each side of lane state (a farther row = its slot centers
    at least gap m farther sideways).
    """
    with open(lot_file) as f:
        lot = yaml.safe_load(f)
    with open(os.path.join(os.path.dirname(lot_file), lot['scene'])) as f:
        spots = yaml.safe_load(f)['parked']
    frame, out = lane_frame(lot_file, state), {}
    at = [(*relative(frame, (p['x'], p['y'], 0.0))[:2], i) for i, p in enumerate(spots)]
    for s in (1, -1):
        mine = [(x, s * y, i) for x, y, i in at if s * y > 0]
        near = min(y for _, y, _ in mine)
        out[s] = [i for _, y, i in sorted(mine) if y < near + gap]  # 차로 앞뒤 순서
    return out


def replica(cfg, lot_file, state, parked, camera=''):
    """Return the synthetic env of lane state with the case's taken slots, seeing
    with the recording's camera (view_cameras entry). The random standing boxes
    around the rows (look_around, extra) are not in the recording: dropped; the
    parked objects are put in the case's taken slots (header).
    """
    env = LookEnv({**cfg, 'lot_map': lot_file})  # 칸 자리 = 녹화와 같은 지도 (look_map)
    env.reset(seed=0, options={'preset': PRESETS[state]})
    env.view = env.views[cfg['view_cameras'].index(camera)]  # 12-19: 무작위였음
    env.mos = Mosaic(env.view, env.lane, cfg, env.np_random)
    for s, order in slot_order(lot_file, state, cfg['row']['par']['depth'][0]).items():
        row = env.lane.rows[s]
        row.taken = tuple(k for k, i in enumerate(order) if i in parked)
    oc, look = cfg['synth']['objects'], cfg['object']  # 찬 칸 물체 = 이 배치
    rows = [r for r in env.lane.rows.values() if r]
    env.lane.scene.objects = [
        o for r in rows for o in objects(env.np_random, r, oc, look)
    ]
    return env


def label(env, L, pose):
    """Return the oracle action of the replica env set to the asker's lane state."""
    env.x, env.y = pose[0], pose[1]
    env.lane.start, env.top, env.backed = L['start'], L['top'], L['backed']
    env.tried, env.looked = dict(L['tried']), list(L['looked'])
    env.turn = 0 if abs(pose[2]) <= np.pi / 4 else -int(np.sign(pose[2]))  # 옆을 봄
    return oracle(env)


def drive(bag, cfg, view, parked, arg):
    """Return the samples (map, vec, action, pose) of one recorded drive."""
    files = sorted(glob.glob(os.path.join(bag, '*.mcap')))
    msgs = [m for f in files for m in read_mcap(f, {IMAGE, TRUTH, TF, DEBUG, arg.scan})]
    truth = np.array(
        [[t, *p] for t, p in (dec_pose_stamped(d) for k, _, d in msgs if k == TRUTH)]
    )
    tf = [x for k, _, d in msgs if k == TF for x in dec_tf(d)]
    ask, rec, env, out = LaneAsk(cfg, view, arg.lot, PRESETS), None, None, []
    done = set()  # 시작한 차로 (노드처럼 차로마다 한 번: 다시 들어와도 새로 안 함)
    for kind, _, d in msgs:
        if kind == DEBUG:
            r = json.loads(dec_string(d))
            if r['state'] in LANES and ask.lane is None and r['state'] not in done:
                ask.start(r['state'])
                done.add(r['state'])
                env = replica(cfg, arg.lot, r['state'], parked, arg.camera)
            ask.record(r)
            rec = r if 'pose' in r else rec
            continue
        if kind not in (IMAGE, arg.scan) or ask.lane is None or rec is None:
            continue
        data = dec_raw_image(d) if kind == IMAGE else dec_scan(d)
        moved = relative(odom_at(truth, rec['t']), odom_at(truth, data[0]))
        p = relative(ask.lane['frame'], compose(rec['pose'], moved))
        pose = (p[0], p[1], float(np.arctan2(np.sin(p[2]), np.cos(p[2]))))
        if kind == arg.scan:
            pts = points(data, mount(tf, data[1]))
            ask.scan(pts, pose)
            env.mos.scan_points(pts, pose)  # 복제 환경 라이다 = 녹화 스캔
            continue
        ob = ask.image(view.cam.rectify(gray(data[1], data[2])), pose)
        env.mos.look(*pose)  # 복제 환경도 같은 자리·방향에서 봄
        if ob is not None:
            out.append((ob['map'], ob['vec'], label(env, ask.lane, pose), pose))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bags', nargs='+')
    ap.add_argument(
        '--lot', default=f'{REPO}/src/pinky_wall_parking_sim/config/lot_v28_map.yaml'
    )
    ap.add_argument('--cases', default=f'{REPO}/tools/sim/cases/lot_center.sh')
    ap.add_argument('--out', default=f'{REPO}/runs/learn/look/simdata')
    ap.add_argument('--camera', default='')
    ap.add_argument('--scan', default='/scan')
    arg = ap.parse_args()
    cfg, cases = load_cfg(), parked_of(arg.cases)
    view = View(arg.camera, cfg['grid'])
    os.makedirs(arg.out, exist_ok=True)
    for bag in arg.bags:
        name = os.path.basename(bag.rstrip('/'))
        case = re.sub(r'_\d+_bag$', '', name)
        if case not in cases:
            print(f'{name}: 조건 {case} 이 cases 파일에 없음, 건너뜀', flush=True)
            continue
        rows = drive(bag, cfg, view, cases[case], arg)
        if not rows:
            print(f'{name}: 물음 0, 건너뜀', flush=True)
            continue
        m, v, a, p = (np.array(c) for c in zip(*rows, strict=True))
        np.savez_compressed(
            os.path.join(arg.out, name + '.npz'), map=m, vec=v, a=a, pose=p
        )
        print(
            f'{name}: {len(a)} 장, 정답 {ACTS} {np.bincount(a, minlength=N_ACT)}',
            flush=True,
        )


if __name__ == '__main__':
    main()
