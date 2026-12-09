# slot_fusion.py: 카메라 칸 선 + 라이다 앞뒤 차 -> 평행 주차 칸 하나

`src/pinky_wall_parking_maneuver/pinky_wall_parking_maneuver/slot_fusion.py` 의 방법 설명 (코드 파일 200 줄 규칙 때문에 따로 둠).

```text
차선 쪽 선 (로봇에 가장 가까운 나란한 긴 선) 의 방향 e, 칸 쪽 법선 n 으로 s (차선을 따라), t (칸 쪽) 좌표를 둔다.
- 방향·차선 쪽 경계: 카메라 차선 쪽 선 (없으면 칸 없음)
- 연석 쪽 경계: 카메라 연석 선 (간격 width +- tol_w), 없으면 표준 폭 width (칸 규격 = 사전 지식)
- 앞뒤 경계: 1) 나눔 선 두 개 (간격 length +- tol_l)  2) 나눔 선 하나 + 표준 길이 (반대쪽은 차 끝과 겹치지 않아야)
             3) 라이다 앞뒤 차 사이 빈 공간 (차체 끝 사이 >= length) 가운데 + 표준 길이
  sure (line_map.lines(sure=True) = 카메라가 믿을 거리 안에서 본 선) 를 넘기면 나눔 선은 그 선만 씀:
  멀리서만 본 나눔 선은 위치가 어긋나 (12-09 실물 8-13 mm) 칸 앞뒤 경계로 쓰지 않음. 차선·연석 선은 lines 그대로
- 칸 띠 (0 < t < 폭) 안의 차 중심이 칸 안에 있으면 "차 있음" -> 빼고, 차체가 칸 안으로 overlap 넘게 들어와도 뺌
- 칸은 카메라 차선 쪽 선이 보인 구간 (+- tol_l) 안에만 둠 (선 밖의 빈 곳을 칸으로 잡지 않게)
- 차선 쪽 선은 로봇 진행 방향과 lane_deg 안으로 나란한 선만 (나눔 선 옆을 지날 때 나눔 선을 고르지 않게),
  그중 로봇에서 선분까지 가장 가까운 선 (무한 직선 거리로 고르면 기울어진 가짜 선이 늘린 쪽으로 가까워 보임)
  고른 선과 lane_merge 안의 나란한 조각은 같은 선으로 묶음 (거리 = 길이 가중 평균, 보인 구간 = 합집합)
- 카메라 후보와 라이다 빈 공간 후보가 같은 칸이면 중심 차이 agree 안일 때만 카메라 (check cam+lidar),
  다르면 라이다 (lidar(cam mismatch)). 한쪽만 있으면 cam only / lidar only. 임시 규칙: 실제 차는 칸 가운데에
  서 있지 않을 수 있어 라이다만으로는 칸 경계가 틀릴 수 있음 -> 카메라 나눔 선 정확도를 높인 뒤 다시 정함
- occ (라이다로 물체가 있다고 본 점, 지도 좌표) 를 넘기면: 칸 사각형 안쪽 (선에서 occ_margin 안쪽) 에 그 점이
  있는 후보는 뺌 (모양과 관계없이 찬 칸). 칸 위치는 카메라가 정하고 라이다는 "칸 안에 물체 없음" 만 확인:
  남은 카메라 후보는 모두 cam+lidar, 카메라 후보와 겹치지 않는 라이다 빈 공간 후보는 lidar only
  (이웃이 핑키가 아니어도 되고, 원통 위치 오차가 칸 위치에 들어가지 않음)
- size_free (표준 크기 없이): 연석 선 (wid_min ~ wid_max 안 가장 가까운 나란한 선) 과 나눔 선 두 개
  (간격 len_min ~ len_max) 를 모두 카메라로 본 칸만 후보. 선 하나 + 표준 길이, 표준 폭, 라이다 빈 공간 칸은 안 씀.
  크기 = 잰 값. 하한·상한은 로봇 크기 (길이 118, 폭 110 mm) 기준 (가짜 칸 거르기)
  DividerMemory (mem) 를 넘기면: 지도에서 사라진 나눔 선 (div_hits 번 이상 본 것) 과 연석 폭 (중간값) 도 씀.
  이웃 나눔 선 간격이 칸 하나 길이 범위를 넘으면 칸 k 개로 나눔 (len_min ~ len_max 에 맞는 k 가 하나일 때만,
  나눈 자리의 변 출처 = pitch). 안 보인 나눔 선 (예: 이웃 물체에 가려짐) 자리를 잰 간격으로 정함
- 후보 순서: check (cam+lidar > cam only > lidar) -> 카메라로 본 앞뒤 변 수 -> 로봇에서 가까운 것
차선 쪽 선 고르기 (pick, frame, classify) 는 lane_frame.py, 차선 기준 (LaneRef) 은 lane_ref.py,
나눔 선 기억 (DividerMemory) 은 divider_memory.py, 설정값과 칸 자료 (FusionParams, FusedSlot, Lines) 는 fusion_params.py
pick_along: 후보 중 check 가 맞는 것을 차선 방향 순서로 세어 n 번째 (빈 칸이 여럿일 때 칸 고르기)
결과 FusedSlot: 중심, 방향 (로봇 진행 방향 쪽), 길이, 폭, side (+1 = 칸이 진행 방향 오른쪽), 변별 출처 + check
diag (dict) 를 넘기면 reason 을 채움: ok / no lane line (나란한 선 수, 가장 긴 길이) / no raw cands (나눔 선 수,
칸 띠 안 차 수) / outside lane, car overlap, occupied (처음 후보 수, 보인 구간 안 후보 수). 차선 쪽 선을 고른 뒤의 이유에는
그 선의 보인 길이 lane_len (m), 로봇 진행 방향과의 각도 lane_deg, 양 끝점 lane_p (지도 mm),
이웃 차마다 칸 띠 안 위치 car_t (mm, 0 ~ 폭 = 띠 안)
```
