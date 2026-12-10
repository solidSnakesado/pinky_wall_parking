# lot_drive.py: 주차장 주행 순서 (상태 기계) 계산

`src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_drive.py` 의 방법 설명 (코드 파일 200 줄 규칙 때문에 따로 둠).

```text
- 차선 바꿈: 지도 (lot_map) 의 평행 줄 탐색 시작 자세로 가는 Reeds-Shepp 경로 (car_path.plan, 회전 반경 = 주차와 같음).
  탐색 시작 = 첫 나눔 선 lead 앞. lead 는 lead_max (시뮬에서 검증된 탐색 출발 거리) 부터 줄여 가며 전진만으로 갈 수 있는
  가장 큰 값 (입구가 줄에 가까워 차선 바꿀 거리가 모자라면 줄임). 줄일 간격 = 경로 점 간격 (CarParams.step)
- 다 찬 줄 (2 단계): 탐색이 END (줄 끝 또는 max_dist 까지 빈 칸 없음) 를 내면 PAR_FULL 판단 기록 (after_row: uturn
  / stop) 뒤 지도의 U 턴 화살표 (lot_v28_map.yaml uturn) 를 차례로 따라가고 (UTURN), 출구 화살표 머리까지 가서 (TO_EXIT)
  EXITED. 지도에 U 턴·출구가 없으면 PAR_FULL 에서 멈춤. 탐색 FAIL (차선 놓침·앞 물체) 은 FAIL
- 화살표 올라타기 (lot_route.join_line): 화살표 선 위 꼬리부터 다음 화살표 쪽으로 경로 점 간격씩 옮기며 전진만으로 닿는
  가장 가까운 점. 도면 화살표 모서리 반경 (120 mm) 이 로봇 최소 회전 반경 (150 mm) 보다 작아 꺾는 곳에 딱 맞출 수 없음.
  버리는 경로: 화살표 선이나 지금 진행 선을 반대쪽으로 넘는 S 자 (벽·칸 쪽으로 크게 돎), 차체 네 모서리가 칸 줄 경계
  (줄의 차선 쪽 선) 를 넘는 경로 (돌 때 뒤끝이 바깥으로 쏠림, 줄 끝에서 칸 쪽으로 기울어 서 있으면 생김)
- 앞 감시 (lot_guard): 지도 길 (ENTER, UTURN, TO_EXIT) 동안 라이다 점이 차체 앞 guard_gap 안 (폭 = 차체 반폭 + 장애물
  여유) 에 2 점 이상이면 멈춰 기다림 (guard_wait 기록), 비켜지면 다시 감 (guard_clear). 탐색 노드 앞 감시와 같은 함수·값
- 자세: 지도 좌표 = 출발 자세 (지도 start) 에서 odom 변화만큼 (odom 원점이 어디든 됨, 실물 누적 odom 도)
- 판단 기록 (학습 데이터): 판단·상태가 바뀔 때마다 dict (record) -> 노드가 lot_drive/debug 에 JSON 으로 발행, bag 녹화.
  내용: t, event, state, park_type, pose (지도 좌표), decision (name, options, choice, rule) 또는 이유
```
