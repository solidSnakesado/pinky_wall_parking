#!/usr/bin/env python3
"""tools/learn/look/look_eval.py - 판단 방법 비교표: 정해진 순서 / 정답 판단 / 학습 모델

역할: 같은 회차 묶음 (학습에 안 쓴 seed = 처음 보는 차로 배치) 에서 방법마다 돌려 비교한다.
      조건: random (회차마다 다른 차로) + config presets (v28 위·아래 차로 꼴, 찬 칸만 무작위).
      지표: 성공률 (빈 칸 주차, 또는 잡을 빈 칸이 없을 때 나감), 평균 시간 s, 회차마다 헛걸음 (줄이 없거나
      확정 못 한 쪽으로 다가감), 못 본 쪽 (그쪽 선을 카메라로 보기 전에 다가감 = 0 이어야 '보고 움직임'),
      후진 횟수, 결과 수 (PARKED / EXIT / MAX_STEPS).
      fixed = 지금 실물의 정해진 순서 (look_oracle.Fixed), oracle = 모방이 따라 한 정답 판단 (위쪽 한계).
실행: python3 tools/learn/look/look_eval.py [모델.zip ...]   (모델 없이 = fixed, oracle 만)
      -> 표를 화면과 runs/learn/look/eval.md 에. 진행: 방법 x 조건마다 한 줄
"""

# --- 표준 라이브러리 ---------------------------------------------------------------
import os  # 경로
import sys  # 인자
from collections import Counter  # 결과 수

# --- 외부 라이브러리 + 이 폴더 ------------------------------------------------------
import numpy as np  # 평균
from look_env import REPO, LookEnv  # 빠른 환경
from look_oracle import Fixed, oracle, run  # 비교 기준, 정답 판단
from look_scene import load_cfg  # 설정

HEAD = '| 방법 | 조건 | 회차 | 성공률 % | 시간 s | 헛걸음 / 회 | 못 본 쪽 / 회 | 후진 / 회 | 보기 / 회 | 결과 |'


def fixed_act():
    f = Fixed()

    def act(env):
        if env.steps == 0:
            f.reset()
        return f.act(env)

    return act


def model_act(path):
    from stable_baselines3 import PPO  # 모델을 줄 때만 필요

    model = PPO.load(path, device='cpu')
    return lambda env: int(model.predict(env.obs(), deterministic=True)[0])


def score(env, act, n, seed0, options):
    """Return the table cells of n episodes of act under one condition."""
    infos = [run(env, act, seed0 + i, options)[0] for i in range(n)]
    res = Counter(i['result'] for i in infos)
    return [
        n,
        f'{np.mean([i["ok"] for i in infos]) * 100:.1f}',
        f'{np.mean([i["time"] for i in infos]):.1f}',
        f'{np.mean([i["wasted"] for i in infos]):.2f}',
        f'{np.mean([i["blind"] for i in infos]):.2f}',
        f'{np.mean([i["backs"] for i in infos]):.2f}',
        f'{np.mean([i["looks"] for i in infos]):.2f}',
        ' '.join(f'{k} {v}' for k, v in sorted(res.items())),
    ]


def main(*models):
    cfg = load_cfg()
    lc, env = cfg['learn'], LookEnv(cfg)
    acts = {'fixed': fixed_act(), 'oracle': oracle}
    acts.update({os.path.basename(m)[:-4]: model_act(m) for m in models})
    lines = [HEAD, '|' + ' --- |' * 10]
    conds = {'random': {}, **{k: {'preset': k} for k in cfg['presets']}}
    for k, (preset, t) in lc['eval_turns'].items():  # 돌아 들어오며 시작 (look_turn)
        conds[k] = {'preset': preset, 'turn': t}
    for name, act in acts.items():
        for cond, opt in conds.items():
            cells = score(env, act, lc['eval_episodes'], lc['seed_eval'], opt)
            lines.append('| ' + ' | '.join(map(str, [name, cond, *cells])) + ' |')
            print(lines[-1], flush=True)
    out = os.path.join(REPO, cfg['out'], 'eval.md')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'저장 {out}', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
