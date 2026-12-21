"""tools/learn/look/test_look_mix.py - 시뮬 자료 섞기 무게 시험

역할: look_mix.weights 가
      - 한 녹화의 같은 판단 자리·같은 정답 장들을 한 장 무게로 합치고 (12-20 입구 앞 후진 되풀이 녹화)
      - balance 면 정답마다 sqrt(가장 많은 무게 / 그 무게) 를 곱하는지 본다
실행: cd ~/pinky_wall_parking && python3 -m pytest -q tools/learn/look/test_look_mix.py
"""

# --- 외부 라이브러리 ---------------------------------------------------------------
import numpy as np  # 배열
from look_mix import weights  # 무게
from look_scene import load_cfg  # 설정

STEP = load_cfg()['drive']['step']


def test_a_loop_at_one_spot_counts_as_one_sample():
    back = [
        (-0.29 + 0.0004 * i, 0.0, 0.0) for i in range(98)
    ]  # 한 판단 칸 안 후진 98 장
    pose = np.array(back + [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)])
    acts = np.array([3] * 98 + [0, 0])
    w = weights((np.zeros(100, int), pose, acts), STEP, balance=False)
    assert np.isclose(w[:98].sum(), 1 / 3) and np.allclose(w[98:], 1 / 3)
    rec = np.array([0] * 49 + [1] * 49 + [0, 0])  # 다른 녹화 = 다른 장면
    w = weights((rec, pose, acts), STEP, balance=False)
    assert np.isclose(w[:98].sum(), 1 / 2)


def test_balance_weighs_the_rare_answer_up_by_the_square_root():
    pose = np.array([(0.1 * i, 0.0, 0.0) for i in range(5)])  # 모두 다른 자리
    acts = np.array([0, 0, 0, 0, 1])
    w = weights((np.zeros(5, int), pose, acts), STEP, balance=True)
    assert np.isclose(w[4] / w[0], 2.0)
