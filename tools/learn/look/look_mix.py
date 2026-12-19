#!/usr/bin/env python3
"""tools/learn/look/look_mix.py - 학습한 모델이 시뮬 그림도 따르게 이어 배우기

역할: 사용자 12-19 승인 (시뮬 그림을 학습에 섞기). 합성 그림으로 배운 모델 (예: dagger_ppo_s9) 을
      모방 학습 (look_train.fit) 으로 더 맞춘다. 반복마다
      - 합성: 모델이 직접 달린 차로 (look_train.collect, 정답 = look_oracle) = 배운 것을 잊지 않게
      - 시뮬: look_sim_data.py 가 녹화로 만든 그림 + 정답. 가치 망의 목표 = 지금 모델이 내는 값
        (시뮬 회차 끝 보상은 모름 -> 가치 망은 건드리지 않음)
      - 시뮬 자료는 모두의 learn.mix.sim_share 몫이 되게 되풀이해 넣음 (시뮬 장 수가 훨씬 적음)
      - learn.mix.balance 면 시뮬 장마다 sqrt(가장 많은 정답 수 / 그 정답 수) 번 넣음 (12-19: 직진 69 %
        자료로 "시뮬이면 직진" 을 외움 -> 적은 다가감·후진 장면에 무게, 제곱근 = 몇 장을 너무 되풀이하지 않게)
      강화학습은 이어 하지 않음 (합성 차로만 쓰므로 시뮬 그림 맞춤이 흩어질 수 있음).
실행: python3 tools/learn/look/look_mix.py <모델.zip> <시뮬 자료 폴더>
      -> <모델>_mix.zip (같은 폴더). 값 = config learn.mix, 맞춤 = learn.bc
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import glob  # 자료 파일
import sys  # 인자
import time  # 시간

# --- 외부 라이브러리 + 이 폴더 ------------------------------------------------------
import numpy as np  # 배열
import torch  # 가치
from look_scene import load_cfg  # 설정
from look_train import collect, fit  # 자료 모으기, 맞춤
from stable_baselines3 import PPO  # 모델


def sim_data(model, folder):
    """Return (maps, vecs, acts, values) of the sim samples in folder; values = the
    model's own value of each (the value net target stays where it is).
    """
    files = sorted(glob.glob(f'{folder}/*.npz'))
    if not files:
        raise SystemExit(f'시뮬 자료 없음: {folder}')
    z = [np.load(f) for f in files]
    maps, vecs = (
        np.concatenate([d['map'] for d in z]),
        np.concatenate([d['vec'] for d in z]),
    )
    acts = np.concatenate([d['a'] for d in z]).astype(int)
    with torch.no_grad():
        obs, _ = model.policy.obs_to_tensor({'map': maps, 'vec': vecs})
        values = model.policy.predict_values(obs).flatten().cpu().numpy()
    print(
        f'시뮬 자료 {len(files)} 녹화 {len(acts)} 장, 정답 직/왼/오/후 '
        f'{np.bincount(acts, minlength=4)}',
        flush=True,
    )
    return maps, vecs, acts, values


def balanced(sim):
    """Repeat each sim sample sqrt(top class count / its class count) times."""
    n = np.bincount(sim[2], minlength=4)
    rep = np.rint(np.sqrt(n.max() / np.maximum(n, 1))).astype(int)
    print(f'무게: 정답 직/왼/오/후 마다 되풀이 {rep}', flush=True)
    return tuple(np.repeat(part, rep[sim[2]], axis=0) for part in sim)


def main(path, folder):
    cfg, t0 = load_cfg(), time.time()
    b, mx = cfg['learn']['bc'], cfg['learn']['mix']
    model = PPO.load(path, device='auto')
    sim = sim_data(model, folder)
    if mx.get('balance'):
        sim = balanced(sim)
    for r in range(mx['rounds']):
        data = ([], [], [], [])
        ok = collect(cfg, data, mx['episodes'], mx['seed'] + r * mx['episodes'], model)
        n = len(data[2])
        k = max(1, round(mx['sim_share'] * n / ((1 - mx['sim_share']) * len(sim[2]))))
        for part, more in zip(data, sim, strict=True):  # 시뮬 자료 k 번 되풀이
            part.extend(list(more) * k)
        print(
            f'반복 {r + 1} / {mx["rounds"]}: 합성 {n} 장 (모델 성공 {ok * 100:.1f} %) '
            f'+ 시뮬 {len(sim[2])} x {k}',
            flush=True,
        )
        fit(model, data, mx['epochs'], b, mx['seed'] + r, f'섞기 {r + 1}')
        hit = np.mean(
            [
                int(model.predict({'map': m, 'vec': v}, deterministic=True)[0]) == a
                for m, v, a in zip(sim[0], sim[1], sim[2], strict=True)
            ]
        )
        print(f'  시뮬 자료 정답과 같은 선택 {hit * 100:.1f} %', flush=True)
    out = path.removesuffix('.zip') + '_mix'
    model.save(out)
    print(f'저장 {out}.zip ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
