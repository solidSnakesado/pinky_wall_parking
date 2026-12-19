# tools/sim/cases/lot_center_rec.sh - 모델 학습용 시뮬 그림 녹화 묶음 (run_cases.sh 가 source)
#
# 역할: 사용자 12-19 승인 (시뮬 그림을 학습에 섞기). lot_center 묶음을 카메라 영상 (/camera/image_raw, camera_info)
#       과 함께 한 번씩 녹화 -> tools/learn/look/look_sim_data.py 가 자리마다 시뮬 그림 + 정답을 만듦.
#       BRAIN=1 이면 줄 고르기를 모델이 함 (lot_center_model 과 같음, 모델 노드를 먼저 띄울 것) = 모델이 스스로
#       가는 자리 (고른 줄의 끝 등) 의 그림도 모음.
# 확인용으로 남기는 조건 (녹화 안 함): full, N3_f, B_r, P3_r (12-18 모델 확인 4 회와 같은 배치).
# 크기: 영상 무압축 640 x 480 x 15 장/s -> 한 회 약 0.3~0.8 GB (12-18 center_cam). 시각이 밀리지 않게 1 배속.
# 실행: RTF=1 OUT=runs/center_rec bash tools/sim/run_cases.sh lot_center_rec        (규칙, 13 조건, 약 1 시간 추정)
#       RTF=1 BRAIN=1 OUT=runs/center_rec_model bash tools/sim/run_cases.sh lot_center_rec  (모델)
source "$(dirname "${BASH_SOURCE[0]}")/lot_center.sh"    # COMMON, CASES, 녹화 토픽, 끝 판정
REPEAT_DEFAULT=1
BAG_TOPICS="$BAG_TOPICS /camera/image_raw /camera/camera_info"
if [ "${BRAIN:-0}" = 1 ]; then
  COMMON="$COMMON brain:=true"
  BAG_TOPICS="$BAG_TOPICS /look_pick/action"
fi
HOLD=" full N3_f B_r P3_r "                              # 확인용 (녹화 안 함)
ALL=("${CASES[@]}")
CASES=()
for c in "${ALL[@]}"; do
  if [[ "$HOLD" != *" ${c%% *} "* ]]; then CASES+=("$c"); fi
done
