#!/usr/bin/env python3
"""tools/learn/look/look_train.py - "선을 보고 다가갈 쪽 고르기" 학습 한 번 (방법 x 시드)

역할: 빠른 환경 (look_env.LookEnv, 회차마다 다른 차로) 에서 바닥 그림 -> 움직임 정책을 학습해 저장:
      bc         = 모방 (정답 판단 look_oracle.oracle 이 달린 회차를 따라 하기)
      dagger     = 모방 뒤, 모델이 직접 달리며 만난 상황마다 정답 판단의 움직임을 받아 다시 맞추기를 반복
                   (권장). 12-17 첫 학습 (모방 -> PPO): 한 번 틀려 정답의 길을 벗어나면 돌아오는 법을 배운
                   적이 없어 직진·후진을 되풀이 (MAX_STEPS 146 / 300) -> 모델이 벗어난 상황을 자료에 넣음.
                   회차의 절반은 평가 때처럼 가장 높은 선택으로 달림 (맴도는 상황이 자료에 들어오게)
      ppo        = PPO 처음부터          dagger_ppo = dagger 뒤 PPO 로 이어 학습
      망 = sb3 MultiInputPolicy (그림은 합성곱, vec 은 그대로 붙임). 값은 config learn.
      드문 움직임 (다가감·후진) 에 가중 (장 수의 역수). 가치 망도 회차 끝 보상으로 같이 맞춤 (빈 가치
      망으로 PPO 를 시작하면 첫 갱신들이 배운 정책을 흩뜨림: 첫 학습 explained_variance 0, approx_kl 0.07).
이어 하기: PPO 는 save_every 스텝마다 <out>/ckpt 에 중간 저장, 같은 명령을 다시 실행하면 이어 감. 끝난 모델은
      건너뜀. 모방·반복 (몇 분) 은 처음부터 다시.
실행: python3 tools/learn/look/look_train.py <bc|dagger|ppo|dagger_ppo> <시드>
      -> runs/learn/look/<방법>_s<시드>.zip (저장소 폴더 기준). 진행: 자료 100 회차마다, 맞춤마다 한 줄
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import glob  # 중간 저장 찾기
import os  # 경로
import re  # 스텝 수 읽기
import sys  # 인자
import time  # 시간

# --- 외부 라이브러리 + 이 폴더 ------------------------------------------------------
import numpy as np  # 배열
import torch  # 학습
from look_env import N_ACT, REPO, LookEnv  # 빠른 환경, 행동 수
from look_oracle import oracle  # 정답 판단
from look_scene import load_cfg  # 설정
from stable_baselines3 import PPO  # 강화학습
from stable_baselines3.common.callbacks import CheckpointCallback  # 중간 저장
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor  # 동시 환경


def play(env, seed, model=None, best=False):
    """Play one episode; the oracle labels every state met. model = who drives (None
    = the oracle itself); best = the model takes its most likely action (as when it
    is evaluated) instead of drawing one. Return (end info, [(obs, oracle action)]).
    """
    obs, _ = env.reset(seed=seed)
    steps = []
    while True:
        label = oracle(env)
        steps.append((obs, label))
        a = label if model is None else int(model.predict(obs, deterministic=best)[0])
        obs, _, done, cut, info = env.step(a)
        if done or cut:
            return info, steps


def collect(cfg, data, episodes, seed0, model=None):
    """Add episodes to data (lists maps, vecs, acts, rets): states met by the driver
    with the oracle action and the discounted end reward (to fit the value net).
    Return the driver's success share.
    """
    env, rw, lc, ok = LookEnv(cfg), cfg['reward'], cfg['learn'], 0
    for i in range(episodes):
        info, steps = play(env, seed0 + i, model, best=i % 2 == 0)  # 절반은 평가처럼
        steps, ok = steps[: lc['dagger']['keep']], ok + info['ok']
        end = (rw['success'] if info['ok'] else rw['fail']) + rw['time_per_s'] * info[
            'time'
        ]
        for k, (obs, a) in enumerate(steps):
            data[0].append(obs['map'])
            data[1].append(obs['vec'])
            data[2].append(a)
            data[3].append(end * lc['ppo']['gamma'] ** (len(steps) - 1 - k))
        if (i + 1) % 100 == 0:
            print(
                f'자료: {i + 1} / {episodes} 회차, 모두 {len(data[2])} 장', flush=True
            )
    return ok / episodes


def fit(model, data, epochs, b, seed, tag):
    """Fit the policy to the oracle actions of data (weighted -log p) and the value
    net to the returns. Return the share of actions picked like the oracle.
    """
    dev, rng, pol = model.device, np.random.default_rng(seed), model.policy
    acts, rets = np.array(data[2]), np.array(data[3], np.float32)
    n = np.bincount(acts, minlength=N_ACT).astype(float)
    wt = len(acts) / (N_ACT * np.maximum(n, 1.0))  # 드문 움직임 (다가감·후진) 에 가중
    wt = torch.as_tensor(wt, device=dev).float()
    opt = torch.optim.Adam(pol.parameters(), lr=b['lr'])
    for ep in range(epochs):
        hit, total = 0, 0.0
        for k in np.array_split(
            rng.permutation(len(acts)), len(acts) // b['batch'] + 1
        ):
            obs = {
                'map': torch.as_tensor(np.stack([data[0][j] for j in k]), device=dev),
                'vec': torch.as_tensor(np.stack([data[1][j] for j in k]), device=dev),
            }
            a, ret = (torch.as_tensor(v[k], device=dev) for v in (acts, rets))
            pi, vf = pol.mlp_extractor(pol.extract_features(obs))
            logit, value = pol.action_net(pi), pol.value_net(vf).flatten()
            loss = torch.nn.functional.cross_entropy(logit, a, weight=wt)
            vloss = torch.nn.functional.mse_loss(value, ret)
            opt.zero_grad()
            (loss + b['value_coef'] * vloss).backward()
            opt.step()
            hit += int((logit.argmax(1) == a).sum())
            total += float(loss.detach()) * len(k)
        print(
            f'{tag} 맞춤 {ep + 1} / {epochs}: {len(acts)} 장, 손실 {total / len(acts):.4f}, '
            f'정답과 같은 선택 {hit / len(acts) * 100:.1f} %',
            flush=True,
        )
    return hit / len(acts)


def imitate(model, cfg, seed, rounds):
    """Imitation: fit to oracle-driven episodes, then rounds times let the model
    drive, add the states it met (oracle actions) and fit again (DAgger).
    """
    lc, data = cfg['learn'], ([], [], [], [])
    b, dg, base = lc['bc'], lc['dagger'], seed * lc['seed_stride']
    collect(cfg, data, b['episodes'], base)
    fit(model, data, b['epochs'], b, seed, '모방')
    for r in range(rounds):
        ok = collect(cfg, data, dg['episodes'], base + (r + 1) * dg['seed_step'], model)
        print(
            f'반복 {r + 1} / {rounds}: 모델이 직접 달린 성공률 {ok * 100:.1f} %',
            flush=True,
        )
        fit(model, data, dg['epochs'], b, seed + r + 1, f'반복 {r + 1}')


def latest(ckpt, name):
    """Return (path, steps) of the newest checkpoint of this model, or (None, 0)."""
    found = [
        (int(re.search(r'_(\d+)_steps\.zip$', p).group(1)), p)
        for p in glob.glob(os.path.join(ckpt, f'{name}_*_steps.zip'))
    ]
    steps, path = max(found, default=(0, None))
    return path, steps


def main(method, seed):
    cfg, t0 = load_cfg(), time.time()
    lc, name = cfg['learn'], f'{method}_s{seed}'
    out = os.path.join(REPO, cfg['out'])
    path, ckpt = os.path.join(out, name), os.path.join(out, 'ckpt')
    if os.path.exists(path + '.zip'):
        print(f'이미 끝남, 건너뜀: {path}.zip', flush=True)
        return
    env = VecMonitor(SubprocVecEnv([lambda: LookEnv(cfg)] * lc['envs']))
    env.seed(seed)
    old, done = latest(ckpt, name)
    if old:
        print(f'이어 학습: {old} ({done} / {lc["steps"]} 스텝)', flush=True)
        model = PPO.load(old, env=env)
    else:
        model = PPO('MultiInputPolicy', env, seed=seed, verbose=1, **lc['ppo'])
        if method != 'ppo':
            imitate(model, cfg, seed, 0 if method == 'bc' else lc['dagger']['rounds'])
    if method.endswith('ppo') and done < lc['steps']:
        save = CheckpointCallback(max(lc['save_every'] // lc['envs'], 1), ckpt, name)
        model.learn(lc['steps'] - done, callback=save, reset_num_timesteps=not old)
    os.makedirs(out, exist_ok=True)
    model.save(path)
    print(f'저장 {path}.zip ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) != 2 or a[0] not in ('bc', 'dagger', 'ppo', 'dagger_ppo'):
        raise SystemExit(__doc__)
    main(a[0], int(a[1]))
