r"""tools/learn/look/look_pick_cmp.py - 시뮬에서 모델이 받은 그림과 학습 (합성) 그림을 나란히 견주기

역할: 사용자 12-18 (try3): 위 N 줄이 다 찬 뒤 줄 끝에서 모델이 "후진해 평행 줄로" 대신 직진 (B_r 0.70) 이나
      갈 수 없는 오른쪽 (P3_r) 을 골랐다. 학습 환경 (look_env) 에서는 같은 상황에 후진 -> 오른쪽으로 간다.
      시뮬 그림이 합성 그림과 다른지 보려고, look_pick_node --save 가 남긴 물음 (npz: map, vec, a, p) 마다
      - 같은 preset (ENTER = v28_upper, TO_EXIT = v28_lower) 의 합성 차로에서 --after 쪽 줄이
        다 차고 반대쪽 줄에 빈 칸이 있는 첫 seed 를 찾아, 그 쪽으로 다가가 줄 끝까지 간 자리
        (look_env 의 다음 판단 자리)
      - 두 그림 (밝기, 본 칸, 라이다) 을 위아래로 붙여 <npz 이름>_cmp.png 로 저장하고,
        vec 과 모델 확률 (직진 / 왼쪽 / 오른쪽 / 후진) 을 둘 다 출력
      - 어느 쪽이 선택을 바꾸는지 가르려고 바꿔 끼운 확률도 출력: 그림·vec 서로 바꿈, 합성 그림의 한 장만
        시뮬 장으로 바꿈 (vec 은 시뮬)
실행: [WSL PC] ~/venv/pinky_learn/bin/python tools/learn/look/look_pick_cmp.py \
        <모델.zip> <npz...> \
        [--after left|right|none] (기본 left = 왼쪽 줄 끝에서 물은 것)
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import argparse  # 인자
import os  # 경로

# --- 외부 라이브러리 ---------------------------------------------------------------
import cv2  # 그림 저장
import numpy as np  # 배열
from look_env import LEFT, RIGHT, LookEnv  # 학습 환경
from look_scene import load_cfg  # 설정

PRESET = {'ENTER': 'v28_upper', 'TO_EXIT': 'v28_lower'}
AFTER = {'left': (LEFT, 1), 'right': (RIGHT, -1), 'none': (None, 0)}
SCALE = 3  # 저장 그림 확대 (보기용)
SEEDS = 2000  # 찾아볼 seed 수 (줄이 다 찰 확률이 약 1/3 이라 넉넉함, 추정)


def probs(model, obs):
    """Return the model action probabilities of an observation."""
    tens, _ = model.policy.obs_to_tensor(obs)
    return [
        round(v, 2)
        for v in model.policy.get_distribution(tens).distribution.probs[0].tolist()
    ]


def synth(preset, after):
    """Return the synthetic observation at the next choice after the after side row
    (all taken, other side with a free slot) was searched to its end, and its seed.
    """
    env, (act, side) = LookEnv(load_cfg()), AFTER[after]
    for seed in range(SEEDS):
        obs, _ = env.reset(seed=seed, options={'preset': preset})
        rows = env.lane.rows
        if act is None:
            return obs, seed
        if (
            rows.get(side)
            and not rows[side].free()
            and rows.get(-side)
            and rows[-side].free()
        ):
            obs, *_ = env.step(act)
            return obs, seed
    raise SystemExit(f'{preset}: {after} 줄이 다 찬 차로를 seed {SEEDS} 안에서 못 찾음')


def strip(pic, text):
    """Return the 3 pictures side by side (travel to the right, left row on top)."""
    img = np.hstack(pic[:, ::-1])
    return cv2.putText(img.copy(), text, (4, 12), 0, 0.4, 255, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('npz', nargs='+')
    ap.add_argument('--after', default='left', choices=list(AFTER))
    arg = ap.parse_args()
    from stable_baselines3 import PPO  # 무거워 여기서

    model, cache = PPO.load(arg.model, device='cpu'), {}
    for path in arg.npz:
        d = np.load(path)
        lane = os.path.basename(path).split('_')[0]
        lane = 'TO_EXIT' if lane == 'TO' else lane
        preset = PRESET[lane]
        if preset not in cache:
            cache[preset] = synth(preset, arg.after)
        env_obs, seed = cache[preset]
        sim = {'map': d['map'], 'vec': d['vec']}
        print(f'== {os.path.basename(path)} ({preset}, 합성 seed {seed})')
        for name, ob in (('시뮬', sim), ('합성', env_obs)):
            vec = [round(float(v), 3) for v in ob['vec']]
            print(f'  {name} vec {vec} 확률 {probs(model, ob)}')
        for name, m, v in (
            ('시뮬 그림 + 합성 vec', sim, env_obs),
            ('합성 그림 + 시뮬 vec', env_obs, sim),
        ):
            print(f'  {name}: 확률 {probs(model, {"map": m["map"], "vec": v["vec"]})}')
        for ch, ch_name in enumerate(
            ('밝기', '본 칸', '라이다')
        ):  # 한 장만 시뮬로 바꿈
            mix = env_obs['map'].copy()
            mix[ch] = d['map'][ch]
            got = probs(model, {'map': mix, 'vec': sim['vec']})
            print(f'  합성 그림에 시뮬 {ch_name} 장: 확률 {got}')
        out = path[:-4] + '_cmp.png'
        cv2.imwrite(
            out, np.vstack([strip(d['map'], 'sim'), strip(env_obs['map'], 'synth')])
        )
        print(f'  그림 {out}')


if __name__ == '__main__':
    main()
