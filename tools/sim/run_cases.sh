#!/usr/bin/env bash
# tools/sim/run_cases.sh - 시뮬 탐색 + 주차를 조건 목록 (cases/<묶음>.sh) 대로 돌리고 결과 표 만들기
#
# 역할: 조건마다 화면 없이 launch -> /slot_search/start 가 보이면 START_WAIT 초 뒤 호출
#       -> "EVAL DONE|STOP|FAIL" 또는 "slot search FAIL" 줄, 아니면 시간 제한 -> 종료 (로그 $OUT/<이름>_<회>.log)
#       시작 전 남은 시뮬 프로세스가 있으면 멈춤. 매 실행 뒤 평가용 이웃 tf (parked_<i>) 를 지움
#       (남으면 다음 실행 평가기가 없는 핑키를 이웃으로 봄, 12-04 확인)
# 시간 제한: 시뮬 시간 LIMIT_SIM 초 -> 벽시계 LIMIT_SIM / RTF 초 (1 배속에서 후진이 끊기던 문제, 12-04)
# 환경 변수: RTF (배속, 기본 2), EXTRA (추가 launch 인자, 예 "use_gpu:=false"), REPEAT (묶음 기본값 대신),
#            OUT (결과 폴더, 기본 runs/<묶음>)
# 실행: cd ~/pinky_wall_parking && bash tools/sim/run_cases.sh slots             (묶음 전체)
#       bash tools/sim/run_cases.sh slots BC_A_f none_C_r                         (이름으로 고르기)
#       RTF=1 OUT=runs/slots_1x bash tools/sim/run_cases.sh slots                 (1 배속)
#       bash tools/sim/run_cases.sh slots --table                                 (다시 돌리지 않고 표만)
# 묶음: ls tools/sim/cases (rev, matrix, slots, start)
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/../.." || exit 1
SET=${1:-}
if [ -z "$SET" ] || [ ! -f "$HERE/cases/$SET.sh" ]; then
  echo "묶음 이름 필요: $(cd "$HERE/cases" && ls | sed 's/\.sh$//' | tr '\n' ' ')"; exit 1
fi
shift
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST PYTHONNOUSERSITE=1
export PYTHONPATH=$PYTHONPATH:$HOME/venv/pinky_ros/lib/python3.12/site-packages
source install/setup.bash
set -u                                                   # ROS setup 파일은 set -u 에서 실패 -> source 뒤에 켬

source "$HERE/cases/$SET.sh"                             # COMMON, CASES, REPEAT_DEFAULT
RTF=${RTF:-2}
EXTRA=${EXTRA:-}
REPEAT=${REPEAT:-$REPEAT_DEFAULT}
OUT=${OUT:-runs/$SET}
START_WAIT=5
LIMIT_SIM=480                                            # 시뮬 시간 한도 (2 배속 = 벽시계 240 s, 이전과 같음)
LIMIT=$(python3 -c "import math; print(math.ceil($LIMIT_SIM / $RTF))")
SIM_PAT='ros2 launch|pinky_mujoco|slot_parallel|slot_search|static_transform_publisher'

clean_tf() {                                             # 평가용 이웃 tf 지우기 (강제 종료 뒤 남는 것)
  pkill -f "static_transform_publisher.*parked_" 2> /dev/null
  sleep 1
}

stop_group() {                                           # INT -> TERM -> KILL, 단계마다 15 s 기다림 (안 꺼지는 노드 대비)
  local pid=$1 sig
  for sig in INT TERM KILL; do
    kill -"$sig" -- "-$pid" 2> /dev/null
    for _ in $(seq 1 15); do
      kill -0 -- "-$pid" 2> /dev/null || break 2
      sleep 1
    done
    echo "  !! 종료 안 됨 ($sig): $(pgrep -g "$pid" -a | grep -v "^$pid " | cut -c60-220 | tr '\n' ';')"
  done
  wait "$pid" 2> /dev/null
  sleep 2
}

mkdir -p "$OUT"
if [[ " $* " != *" --table "* ]]; then
  clean_tf
  n=$(pgrep -fc "$SIM_PAT")
  if [ "$n" != 0 ]; then
    echo "남은 시뮬 프로세스 $n 개, 중단:"; pgrep -fa "$SIM_PAT" | cut -c1-160; exit 1
  fi
  echo "묶음 $SET, 배속 $RTF, 벽시계 한도 $LIMIT s, 반복 $REPEAT, 결과 $OUT, 추가 인자 '${EXTRA}'"
  for c in "${CASES[@]}"; do
    read -r tag args <<< "$c"
    if [ $# -gt 0 ] && [[ ! " $* " == *" $tag "* ]]; then continue; fi
    for k in $(seq 1 "$REPEAT"); do
      log="$OUT/${tag}_${k}.log"
      echo "=== ${tag}_${k}: $args $(date +%H:%M:%S)"
      # shellcheck disable=SC2086                        # 인자 목록은 공백으로 나눠야 함
      setsid ros2 launch pinky_wall_parking_maneuver slot_parallel_sim.launch.py $COMMON $args \
          rtf:="$RTF" viewer:=false $EXTRA < /dev/null > "$log" 2>&1 &
      pid=$!
      for _ in $(seq 1 60); do
        ros2 service list 2> /dev/null | grep -q "^/slot_search/start$" && break
        sleep 1
      done
      sleep "$START_WAIT"
      timeout 10 ros2 service call /slot_search/start std_srvs/srv/Trigger < /dev/null > /dev/null 2>&1
      for _ in $(seq 1 "$LIMIT"); do
        grep -qE "EVAL (DONE|STOP|FAIL)|slot search FAIL" "$log" && break
        sleep 1
      done
      grep -qE "EVAL (DONE|STOP|FAIL)|slot search FAIL" "$log" || echo "  !! 시간 제한 ($LIMIT s) 으로 종료"
      stop_group "$pid"
      clean_tf
    done
  done
fi

python3 "$HERE/table.py" "$OUT"
