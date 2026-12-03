# GLIM4-A/DCL TRUE 1M V2 판정

날짜: 2026-08-31  
판정: `SEALED_FAIL_RESOURCE_JOB_MEMORY`  
실행 횟수: `1`  
재실행: `금지`

## 권위 산출물

- code: `GLIM4_A_DCL_TRUE_1M_V2.py`
- code SHA-256: `2372454c04db2b539a197eaef06b4f5890958085591611cf8fbb46d442fe90f1`
- result: `GLIM4_A_DCL_TRUE_1M_V2_RESULT_20260831.json`
- result SHA-256: `2cc626f0b1b7325e57cdf358cb4fcfc282b7eab56482532b6d4e29c14dbac80a`
- output artifact: 없음

## 확인된 사실

사전등록된 TRUE 1M 명령을 CPU로 정확히 한 번 실행했다. worker 0이 `MemoryError`로 종료했고
runner 판정은 `DCL_V2_1M_CLOSED`였다.

| 항목 | 고정 gate | 실측 | 판정 |
|---|---:|---:|---|
| Job memory | `<469,762,048 B` | `469,925,888 B` | FAIL, `+163,840 B` |
| worker/process peak | 참고 | `461,824,000 B` | 기록 |
| supervisor peak | `<67,108,864 B` | `30,629,888 B` | PASS |
| conservative combined | `<536,870,912 B` | `500,555,776 B` | PASS |
| elapsed | `<=60 s` | `13.8632498 s` | 종료 시점까지 PASS |

GPU 경로는 비활성화됐다. output은 생성되지 않았고 result만 남았다.

## 주장 경계

- 맞음: V2 구현은 사전등록한 448 MiB Job hard gate를 넘었다.
- 틀림: 전체 512 MiB를 넘었다는 주장. 합산 실측은 약 `477.37 MiB`였다.
- 미확인: DCL `Compose(State(A),State(B)) = State(A++B)`의 natural 1M exactness.
  첫 physical summary 전에 종료되어 Catalan hash와 DSW 11-array 비교까지 도달하지 못했다.

따라서 이 결과는 DCL 합성 대수의 수학적 반증이 아니라 V2 구현 계약의 공학적 실패다. 그러나
사전등록은 어느 gate든 실패하면 폐쇄하도록 고정했으므로 V2는 종료한다.

## 봉인 범위

- 같은 코드 재실행 금지
- Job gate 상향 후 재실행 금지
- event cap, chunk 수, merge buffer를 사후 조정한 V2 수리판 금지
- 10M 진입 금지

다음 후보는 이 실패를 노브 조정으로 수리하지 않고, worker live-state 자체가 정적으로 더 작은
비동형 Writer/Compose 불변량을 먼저 제시해야 한다.
