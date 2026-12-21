# tools/sim/cases/lot_center_rand.sh - 모델 학습용 무작위 배치 녹화 묶음 (run_cases.sh 가 source)
#
# 역할: 사용자 12-19 승인 (무작위 배치 녹화 늘리기). lot_center_rec (카메라 녹화, BRAIN=1 이면 모델) 과 같은
#       설정에 빈 칸 배치만 무작위 40 개로 바꿈. 12-19 섞기 학습은 시뮬 자료 845 장 (다가감·후진 260 장) 으로
#       "시뮬 그림이면 직진" 을 외움 -> 배치를 늘려 같은 그림에서 칸 차이를 배우게 함.
# 배치: 빈 칸 1~4 개 (1, 1, 2, 2, 3, 4 중 고름), P7 (9) 은 늘 주차 (lot_center 와 같음), 확인용 배치 (full,
#       N3, B, P3 하나만 빔) 와 같은 배치는 뺌. python random.Random(1219) 로 한 번 뽑아 적어 둠 (고정).
#       slot = 빈 칸 중 번호가 가장 작은 칸 (평가 정답 아님, 학습 자료만 씀), 줄 끝 주석 = 빈 칸 이름.
# 크기: 규칙 한 회 약 0.5 GB, 4 분 (12-19 center_rec 13 회 7.1 GB) -> 40 회 약 22 GB, 2.5~3 시간 (추정)
# 실행: RTF=1 RESUME=1 OUT=runs/center_rand bash tools/sim/run_cases.sh lot_center_rand
#       자료: look_sim_data.py runs/center_rand/*_bag --cases tools/sim/cases/lot_center_rand.sh
source "$(dirname "${BASH_SOURCE[0]}")/lot_center_rec.sh"   # COMMON, free, 녹화 토픽, BRAIN
# 끝 = 주행 스스로의 끝 (주차·출구·실패). slot:= 은 평가 정답이 아니라서 다른 칸에 주차하면 EVAL DONE 이 안 나와
# 시간 한도까지 서 있었음 (12-20 center_rand_model2 6 회)
END_PAT="lot drive (PARKED|EXITED|FAIL)"
CASES=(
  "r00       slot:=P4 park_type:=front entry_gear:=1  parked:=$(free 6 12 13)"  # P4_M3_M4
  "r01       slot:=N4 park_type:=front entry_gear:=1  parked:=$(free 20)"  # N4
  "r02       slot:=B park_type:=rear  entry_gear:=1  parked:=$(free 1 7 19)"  # B_P5_N3
  "r03       slot:=P2 park_type:=rear  entry_gear:=1  parked:=$(free 4 6 21)"  # P2_P4_N5
  "r04       slot:=M4 park_type:=rear  entry_gear:=1  parked:=$(free 13)"  # M4
  "r05       slot:=P5 park_type:=rear  entry_gear:=1  parked:=$(free 7 12 15 23)"  # P5_M3_M6_N7
  "r06       slot:=B park_type:=rear  entry_gear:=1  parked:=$(free 1 12)"  # B_M3
  "r07       slot:=P1 park_type:=rear  entry_gear:=1  parked:=$(free 3)"  # P1
  "r08       slot:=A park_type:=rear  entry_gear:=1  parked:=$(free 0 16 19)"  # A_M7_N3
  "r09       slot:=B park_type:=front entry_gear:=1  parked:=$(free 1 6 10)"  # B_P4_M1
  "r10       slot:=C park_type:=front entry_gear:=1  parked:=$(free 2 3 14 23)"  # C_P1_M5_N7
  "r11       slot:=M2 park_type:=front entry_gear:=1  parked:=$(free 11 19)"  # M2_N3
  "r12       slot:=P2 park_type:=rear  entry_gear:=1  parked:=$(free 4 13 15)"  # P2_M4_M6
  "r13       slot:=P2 park_type:=front entry_gear:=1  parked:=$(free 4 13 14)"  # P2_M4_M5
  "r14       slot:=A park_type:=rear  entry_gear:=1  parked:=$(free 0 3)"  # A_P1
  "r15       slot:=N6 park_type:=rear  entry_gear:=1  parked:=$(free 22)"  # N6
  "r16       slot:=M4 park_type:=front entry_gear:=1  parked:=$(free 13 23)"  # M4_N7
  "r17       slot:=P6 park_type:=rear  entry_gear:=1  parked:=$(free 8)"  # P6
  "r18       slot:=C park_type:=front entry_gear:=1  parked:=$(free 2 21)"  # C_N5
  "r19       slot:=A park_type:=front entry_gear:=1  parked:=$(free 0)"  # A
  "r20       slot:=M7 park_type:=rear  entry_gear:=1  parked:=$(free 16 17 20 23)"  # M7_N1_N4_N7
  "r21       slot:=N5 park_type:=front entry_gear:=1  parked:=$(free 21)"  # N5
  "r22       slot:=B park_type:=front entry_gear:=1  parked:=$(free 1 7)"  # B_P5
  "r23       slot:=M5 park_type:=rear  entry_gear:=1  parked:=$(free 14 18)"  # M5_N2
  "r24       slot:=P1 park_type:=front entry_gear:=1  parked:=$(free 3 10 17 18)"  # P1_M1_N1_N2
  "r25       slot:=M5 park_type:=rear  entry_gear:=1  parked:=$(free 14)"  # M5
  "r26       slot:=M6 park_type:=front entry_gear:=1  parked:=$(free 15)"  # M6
  "r27       slot:=C park_type:=front entry_gear:=1  parked:=$(free 2 6 16 22)"  # C_P4_M7_N6
  "r28       slot:=C park_type:=rear  entry_gear:=1  parked:=$(free 2 22)"  # C_N6
  "r29       slot:=M5 park_type:=rear  entry_gear:=1  parked:=$(free 14 23)"  # M5_N7
  "r30       slot:=C park_type:=rear  entry_gear:=1  parked:=$(free 2 11)"  # C_M2
  "r31       slot:=M2 park_type:=front entry_gear:=1  parked:=$(free 11 13 22)"  # M2_M4_N6
  "r32       slot:=M3 park_type:=rear  entry_gear:=1  parked:=$(free 12 13 14)"  # M3_M4_M5
  "r33       slot:=P2 park_type:=rear  entry_gear:=1  parked:=$(free 4 5 19 20)"  # P2_P3_N3_N4
  "r34       slot:=P1 park_type:=front entry_gear:=1  parked:=$(free 3 4 7 8)"  # P1_P2_P5_P6
  "r35       slot:=M1 park_type:=front entry_gear:=1  parked:=$(free 10 17 20 23)"  # M1_N1_N4_N7
  "r36       slot:=P4 park_type:=rear  entry_gear:=1  parked:=$(free 6)"  # P4
  "r37       slot:=P5 park_type:=rear  entry_gear:=1  parked:=$(free 7 8 12 17)"  # P5_P6_M3_N1
  "r38       slot:=B park_type:=rear  entry_gear:=1  parked:=$(free 1 6)"  # B_P4
  "r39       slot:=M7 park_type:=rear  entry_gear:=1  parked:=$(free 16)"  # M7
)
