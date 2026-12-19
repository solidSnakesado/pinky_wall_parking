# tools/sim/cases/lot_center_cam.sh - 차로 가운데 주행을 카메라 영상까지 녹화하는 작은 묶음
# (run_cases.sh 가 source)
#
# 역할: 학습한 "선을 보고 다가갈 쪽 고르기" 모델 (tools/learn/look) 을 지금 판 (v28) 의 시뮬 영상으로
#       확인하려고 (사용자 12-18), lot_center 묶음의 조건 몇 개를 영상 (/camera/image_raw, 정보 /camera/camera_info) 과 함께
#       녹화한다. 주행은 lot_center 와 똑같음 (규칙 주행). 녹화로 모델 입력 그림을 다시 만들어 자리마다 모델의
#       선택을 본다 (주행 코드는 안 건드림).
# 조건: full = 모든 칸 주차 (위·아래 차로를 끝까지 가운데로 달림), N3_f / B_r / P3_r = 빈 칸 하나 (규칙이 그 줄로
#       가기 전까지의 가운데 주행 영상). 이름·인자는 lot_center.sh 와 같음.
# 크기: 영상은 압축 없이 640 x 480, 초당 15 장 -> 한 회 약 1~2 GB (추정). 시각이 밀리지 않게 1 배속 권장.
# 실행: RTF=1 OUT=runs/center_cam bash tools/sim/run_cases.sh lot_center_cam  (4 조건 x 1 회, 약 15 분 (추정))
source "$(dirname "${BASH_SOURCE[0]}")/lot_center.sh"    # COMMON, CASES, 녹화 토픽, 끝 판정
REPEAT_DEFAULT=1
BAG_TOPICS="$BAG_TOPICS /camera/image_raw /camera/camera_info"
KEEP=" full N3_f B_r P3_r "                              # 이 묶음에서 쓸 조건 이름
ALL=("${CASES[@]}")
CASES=()
for c in "${ALL[@]}"; do
  if [[ "$KEEP" == *" ${c%% *} "* ]]; then CASES+=("$c"); fi
done
