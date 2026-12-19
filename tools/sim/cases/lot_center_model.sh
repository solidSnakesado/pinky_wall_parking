# tools/sim/cases/lot_center_model.sh - 차로 가운데 주행의 줄 고르기를 학습 모델이 하는 묶음 (run_cases.sh 가 source)
#
# 역할: 사용자 12-18 승인 (2 단계 = 학습 모델을 시뮬 주행에 연결). lot_center 묶음과 같은 조건·같은 지표에 brain:=true
#       만 더함 = 줄 고르기 (직진 / 왼쪽 / 오른쪽 / 후진) 는 tools/learn/look/look_pick_node.py 의 모델이 하고,
#       다가간 뒤 탐색·주차·U 턴·출구는 규칙 그대로 (lot_brain.py). 규칙 묶음 (lot_center) 결과와 비교.
#       모델 노드가 안 떠 있으면 늘 직진과 같음 (선택이 안 오면 그대로 달림) -> 먼저 둘째 터미널에서 노드를 띄울 것.
#       녹화에 모델 선택 (/look_pick/action) 도 넣음.
# 실행: 둘째 터미널에 look_pick_node.py (같은 DOMAIN, 그 파일 머리말) -> 첫 터미널에서
#       OUT=runs/center_model bash tools/sim/run_cases.sh lot_center_model  (17 조건 x 3 회, 약 2~2.5 시간 (추정))
source "$(dirname "${BASH_SOURCE[0]}")/lot_center.sh"    # COMMON, CASES, 녹화 토픽, 끝 판정
COMMON="$COMMON brain:=true"
BAG_TOPICS="$BAG_TOPICS /look_pick/action"
