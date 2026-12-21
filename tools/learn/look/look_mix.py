#!/usr/bin/env python3
"""tools/learn/look/look_mix.py - 학습한 모델이 시뮬 그림도 따르게 이어 배우기

역할: 사용자 12-19 승인 (시뮬 그림을 학습에 섞기). 합성 그림으로 배운 모델 (예: dagger_ppo_s9) 을
      모방 학습 (look_train.fit) 으로 더 맞춘다. 반복마다
      - 합성: 모델이 직접 달린 차로 (look_train.collect, 정답 = look_oracle) = 배운 것을 잊지 않게
      - 시뮬: look_sim_data.py 가 녹화로 만든 그림 + 정답. 가치 망의 목표 = 지금 모델이 내는 값
        (시뮬 회차 끝 보상은 모름 -> 가치 망은 건드리지 않음)
      - 시뮬 자료는 반복마다 모두의 learn.mix.sim_share 몫만큼 무게대로 뽑아 넣음 (12-20: 전엔 되풀이 수
        k = max(1, ...) 라 시뮬이 더 많으면 줄일 수 없어 7430 장 대 합성 1702~4720 장 = 몫 0.3 을 안 지킴)
      - 무게: 한 녹화에서 같은 판단 자리 (자세를 drive.step·보기 30 도 칸으로) + 같은 정답은 모두 합쳐 한 장
        (12-20: 입구 앞 후진 되풀이 녹화 r15·r27·r28 이 후진 정답 1331 장 중 780 장 = 한 자리가 자료를 차지;
        정답은 그대로, 같은 장면의 수만 셈에서 하나로). learn.mix.balance 면 그 위에 정답마다
        sqrt(가장 많은 정답 무게 / 그 정답 무게) (12-19: 직진 69 % 자료로 "시뮬이면 직진" 을 외움)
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
from look_env import ACTS, N_ACT  # 행동 이름·수
from look_scene import load_cfg  # 설정
from look_spin import SHOTS, SWEEP  # 보기 한 장 사이 각 = 판단 자리 방향 칸
from look_train import collect, fit  # 자료 모으기, 맞춤
from stable_baselines3 import PPO  # 모델


def sim_data(model, folder):
    """Return (maps, vecs, acts, values) of the sim samples in folder; values = the
    model's own value of each (the value net target stays where it is), and the
    key (recording, pose cell, answer) of each sample (weights).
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
    rec = np.concatenate([np.full(len(d['a']), i) for i, d in enumerate(z)])
    pose = np.concatenate([d['pose'] for d in z])
    with torch.no_grad():
        obs, _ = model.policy.obs_to_tensor({'map': maps, 'vec': vecs})
        values = model.policy.predict_values(obs).flatten().cpu().numpy()
    print(
        f'시뮬 자료 {len(files)} 녹화 {len(acts)} 장, 정답 {ACTS} '
        f'{np.bincount(acts, minlength=N_ACT)}',
        flush=True,
    )
    return (maps, vecs, acts, values), (rec, pose, acts)


def weights(key, step, balance):
    """Return the draw probability of each sim sample: the samples of one recording
    at one decision cell (x, y in step, yaw in SWEEP / SHOTS) with one answer share one
    weight, then (balance) sqrt(top answer weight / its answer weight).
    """
    rec, pose, acts = key
    cell = np.floor(pose / np.array([step, step, SWEEP / SHOTS])).astype(int)
    _, inv, cnt = np.unique(
        np.column_stack([rec, cell, acts]),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    w = 1.0 / cnt[inv.ravel()]
    n = np.bincount(acts, weights=w, minlength=N_ACT)
    print(
        f'판단 자리 {len(cnt)} 곳 / {len(acts)} 장, 정답 {ACTS} 무게 {np.round(n, 1)}',
        flush=True,
    )
    if balance:
        w = w * np.sqrt(n.max() / n[acts])
    return w / w.sum()


def main(path, folder):
    cfg, t0 = load_cfg(), time.time()
    b, mx = cfg['learn']['bc'], cfg['learn']['mix']
    model = PPO.load(path, device='auto')
    sim, key = sim_data(model, folder)
    w = weights(key, cfg['drive']['step'], mx.get('balance'))
    for r in range(mx['rounds']):
        data = ([], [], [], [])
        ok = collect(cfg, data, mx['episodes'], mx['seed'] + r * mx['episodes'], model)
        n = len(data[2])
        m = round(mx['sim_share'] * n / (1 - mx['sim_share']))  # 모두의 sim_share 몫
        pick = np.random.default_rng(mx['seed'] + r).choice(len(w), size=m, p=w)
        for part, more in zip(data, sim, strict=True):  # 시뮬 자료 무게대로 m 장
            part.extend(list(more[pick]))
        print(
            f'반복 {r + 1} / {mx["rounds"]}: 합성 {n} 장 (모델 성공 {ok * 100:.1f} %) '
            f'+ 시뮬 {m} 장 (다른 장면 {len(np.unique(pick))})',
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
