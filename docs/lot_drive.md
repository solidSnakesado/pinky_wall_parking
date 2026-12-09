# lot_drive.py: 주차장 주행 순서 (상태 기계) 계산

`src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/lot_drive.py` 의 방법 설명 (코드 파일 200 줄 규칙 때문에 따로 둠).

```text
- 차선 바꿈: 지도 (lot_map) 의 평행 줄 탐색 시작 자세로 가는 Reeds-Shepp 경로 (car_path.plan, 회전 반경 = 주차와 같음).
  탐색 시작 = 첫 나눔 선 lead 앞. lead 는 lead_max (시뮬에서 검증된 탐색 출발 거리) 부터 줄여 가며 전진만으로 갈 수 있는
  가장 큰 값 (입구가 줄에 가까워 차선 바꿀 거리가 모자라면 줄임). 줄일 간격 = 경로 점 간격 (CarParams.step)
- 자세: 지도 좌표 = 출발 자세 (지도 start) 에서 odom 변화만큼 (odom 원점이 어디든 됨, 실물 누적 odom 도)
- 판단 기록 (학습 데이터): 판단·상태가 바뀔 때마다 dict (record) -> 노드가 lot_drive/debug 에 JSON 으로 발행, bag 녹화.
  내용: t, event, state, park_type, pose (지도 좌표), decision (name, options, choice, rule) 또는 이유
```
