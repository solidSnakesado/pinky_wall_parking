r"""tools/learn/look/look_bag.py - 녹화한 가운데 주행에서 학습한 모델이 자리마다 무엇을 고르는지 확인

역할: 모델은 합성 바닥 그림으로만 배웠다. 시뮬 (MuJoCo) 가운데 주행 녹화의 카메라 영상·라이다로 같은 꼴의 그림
      (look_floor.Floor) 을 만들고, 차로를 step 만큼 갈 때마다 모델에게 물어 선택을 적는다. 주행 코드는 그대로다
      (로봇은 녹화된 대로 달렸고, 모델의 선택은 "여기서 나라면" 일 뿐 = 다가간 뒤의 상황은 못 봄).
      - 차로 좌표 = 주행이 아는 지도 자세로 정함 (look_lane.py: 입구 화살표로 고친 뒤의 자세가 닻)
      - 차로를 벗어나면 (끝을 지나거나, 옆으로 가장 가까운 줄 입구 거리보다 멀어지면) 거기서 끝
      - 출력: 자리마다 [간 거리, 옆 치우침, 방향, 선택, 선택 확률] 표와 모델이 본 그림 (밝기 | 본 칸 | 라이다).
        옆 치우침이 학습 범위 (lane.lateral) 밖인 자리는 '*' 표시 = 모델이 배운 적 없는 자리.
        자리마다 모델이 받은 그림과 자세는 <녹화 이름>.npz 로도 남김 (합성 그림과 견주어 보는 자료)
실행: [WSL PC] cd ~/pinky_look_ws && PYTHONNOUSERSITE=1 ~/venv/pinky_learn/bin/python \
        tools/learn/look/look_bag.py runs/learn/look/dagger_ppo_s3.zip \
        runs/center_cam/*_bag
      --lot 지도 파일 (기본 v28), --preset v28_upper (차로 길이),
      --camera 파일 (기본 '' = 시뮬 카메라), --scan /scan, --every 4 (그림은 이 자리마다 한 장)
      --drop lidar before = 원인 가르기: lidar = 라이다 장을 비움, before = 차로 시작 전에 본 것을 버림
      (학습 때처럼 차로 시작에서 처음 봄). 표 끝의 '선택 줄' = 자리 순서대로 선택 첫 글자 (직 왼 오 후 좌 우)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import argparse  # 인자
import glob  # 녹화 파일
import os  # 경로
import sys  # 패키지 경로

# --- 외부 라이브러리 ---------------------------------------------------------------
import cv2  # 그림 저장
import numpy as np  # 배열
from look_floor import Floor  # 녹화로 만드는 그림
from look_lane import DEBUG, anchor, lane_frame  # 차로 좌표
from look_scene import REPO, load_cfg  # 설정
from look_view import View  # 카메라 시야
from pinky_wall_parking_maneuver.pose_math import compose, relative  # noqa: E402

sys.path.insert(0, os.path.join(REPO, 'tools/real'))  # 녹화 읽개
from bag_decode import mount, odom_at  # noqa: E402  라이다 자리, 시각의 자세
from bag_msgs import (  # noqa: E402
    dec_pose_stamped,
    dec_raw_image,
    dec_scan,
    dec_tf,
)
from bag_read import read_mcap  # noqa: E402

NAMES = ('직진', '왼쪽', '오른쪽', '후진', '좌보기', '우보기')  # look_env 행동
IMAGE, TRUTH, TF = '/camera/image_raw', '/ground_truth', '/tf_static'


def gray(pix, enc):
    """Return the gray image of decoded pixels (mono8 / rgb8 / bgr8)."""
    if pix.shape[2] == 1:
        return pix[:, :, 0]
    return cv2.cvtColor(
        pix, cv2.COLOR_RGB2GRAY if enc == 'rgb8' else cv2.COLOR_BGR2GRAY
    )


def points(scan, at):
    """Return the scan hits (N, 2) in the robot frame (lidar mounted at pose at)."""
    _, _, a0, da, rmin, rmax, r = scan
    ok = np.isfinite(r) & (r > rmin) & (r < rmax)
    a = at[2] + a0 + da * np.arange(len(r))[ok]
    return np.column_stack([at[0] + r[ok] * np.cos(a), at[1] + r[ok] * np.sin(a)])


def observe(floor, pose, back, memory=(0.0, 0.0), tried=(0.0, 0.0), drop=()):
    """Return the model input at the lane pose (back = -start x; memory = (backed
    off from the farthest x, backed in all), tried = left / right approaches / 3 =
    look_env vec; drop 'lidar' = with an empty lidar picture).
    """
    pic = floor.window(pose[0])
    pic[2] *= 'lidar' not in drop
    vec = np.array([pose[1], *tried, pose[0] + back, *memory], np.float32)
    return {'map': pic, 'vec': vec}


def ask(model, floor, pose, drop, back, memory=(0.0, 0.0), tried=(0.0, 0.0)):
    """Return the model choice, its action probabilities and its input at the lane
    pose (observe).
    """
    obs = observe(floor, pose, back, memory, tried, drop)
    return (*choose(model, obs), obs)


def choose(model, obs):
    """Return the model choice and its action probabilities for an input."""
    tens, _ = model.policy.obs_to_tensor(obs)
    probs = model.policy.get_distribution(tens).distribution.probs[0]
    return int(model.predict(obs, deterministic=True)[0]), probs.tolist()


def replay(bag, model, view, cfg, arg):
    """Return [(pose, choice, probabilities, picture)] of one recorded drive."""
    files = sorted(glob.glob(os.path.join(bag, '*.mcap')))
    msgs = [m for f in files for m in read_mcap(f, {IMAGE, TRUTH, TF, DEBUG, arg.scan})]
    truth = np.array(
        [[t, *p] for t, p in (dec_pose_stamped(d) for k, _, d in msgs if k == TRUTH)]
    )
    tf = [x for k, _, d in msgs if k == TF for x in dec_tf(d)]
    length, edge = cfg['presets'][arg.preset]['length'], cfg['row']['entrance'][0]
    known, was = anchor(msgs, truth)
    frame, back = lane_frame(arg.lot), None
    floor, step, out = Floor(view, length, cfg), cfg['drive']['step'], []
    for kind, _, d in msgs:
        if kind not in (IMAGE, arg.scan):
            continue
        data = dec_raw_image(d) if kind == IMAGE else dec_scan(d)
        moved = relative(was, odom_at(truth, data[0]))  # 닻에서 움직인 만큼
        pose = relative(frame, compose(known, moved))
        x, y, a = pose = (
            pose[0],
            pose[1],
            float(np.arctan2(np.sin(pose[2]), np.cos(pose[2]))),
        )
        back = -x if back is None else back  # 출발 자리 (차로 시작 뒤)
        if pose[0] > length or abs(y) > edge:
            break  # 차로를 벗어남 (줄로 다가가거나 끝)
        if pose[0] < 0.0 and 'before' in arg.drop:
            continue  # 차로 시작 전에 본 것은 버림
        if kind == arg.scan:
            floor.hit(points(data, mount(tf, data[1])), pose)
            continue
        floor.see(view.cam.rectify(gray(data[1], data[2])), pose)
        if pose[0] >= len(out) * step:
            a, probs, obs = ask(model, floor, pose, arg.drop, back)
            out.append((pose, a, probs, obs['map']))
    return out


def report(name, rows, out_dir, every, lateral):
    """Print the choice table of one drive and save the pictures the model saw
    ('*' = sideways offset outside the trained range lateral).
    """
    lines = ['| 간 거리 m | 옆 m | 방향 도 | 선택 | 확률 ' + ' / '.join(NAMES) + ' |']
    lines.append('|' + ' --- |' * 5)
    for (x, y, a), act, probs, _ in rows:
        p = ' / '.join(f'{v:.2f}' for v in probs)
        far = '' if lateral[0] <= y <= lateral[1] else ' *'
        lines.append(
            f'| {x:.2f} | {y:+.3f}{far} | {np.degrees(a):+.1f} | {NAMES[act]} | {p} |'
        )
    lines.append('선택 줄: ' + ''.join(NAMES[r[1]][0] for r in rows))
    print(f'\n## {name} ({len(rows)} 자리)\n' + '\n'.join(lines), flush=True)
    strips = [  # 진행 방향이 오른쪽, 위가 왼쪽 줄
        cv2.putText(
            np.hstack(pic[:, ::-1]), f'{pose[0]:.2f} {act}', (4, 12), 0, 0.4, 255, 1
        )
        for pose, act, _, pic in rows[::every]
    ]
    if strips:
        cv2.imwrite(os.path.join(out_dir, name + '.png'), np.vstack(strips))
    np.savez_compressed(  # 모델이 받은 그림 그대로 (합성 그림과 견주어 보는 자료)
        os.path.join(out_dir, name + '.npz'),
        pose=np.array([r[0] for r in rows]),
        map=np.array([r[3] for r in rows]),
    )
    with open(os.path.join(out_dir, name + '.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('bags', nargs='+')
    ap.add_argument(
        '--lot', default=f'{REPO}/src/pinky_wall_parking_sim/config/lot_v28_map.yaml'
    )
    ap.add_argument('--preset', default='v28_upper')
    ap.add_argument('--camera', default='')
    ap.add_argument('--scan', default='/scan')
    ap.add_argument('--drop', nargs='*', default=[], choices=['lidar', 'before'])
    ap.add_argument('--every', type=int, default=4)  # 그림은 이 자리마다 한 장
    arg = ap.parse_args()
    from stable_baselines3 import PPO  # 무거워 여기서

    cfg = load_cfg()
    model, view = PPO.load(arg.model, device='cpu'), View(arg.camera, cfg['grid'])
    out_dir = os.path.join(REPO, cfg['out'], 'bag')
    os.makedirs(out_dir, exist_ok=True)
    for bag in arg.bags:
        print(f'읽는 중 {bag}', flush=True)
        name = '_'.join([os.path.basename(bag.rstrip('/')), *arg.drop])
        rows = replay(bag, model, view, cfg, arg)
        report(name, rows, out_dir, arg.every, cfg['lane']['lateral'])
    print(f'저장 {out_dir}', flush=True)


if __name__ == '__main__':
    main()
