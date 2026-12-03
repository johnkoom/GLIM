# GLIM4-01 먼복사 identity 천장

날짜: 2026-09-03
판정: `ORACLE_FAR_IDENTITY_CEILING`
코드: `GLIM4_01_FAR_IDENTITY_CEILING_ORACLE_LOCAL.py`

먼복사 270점에서 창 안 동일 토큰 등장 횟수 k에 대해
`log2(k)` uniform 천장. 포인터·TOKEN 표 아님.

## far 칸 BPC

| | hangul_far | w2 far | w3 far |
|---|---:|---:|---:|
| identity 천장 | **0.309** | 0.339 | 0.298 |
| 4-01 30M | 4.193 | 3.889 | 2.472 |
| T64 30M | 3.793 | 3.276 | 2.392 |

창 안에 정답 글자가 **있는데** 4-01은 4.19, T64는 3.79.
identity는 0.31 — 비트스트림이 char 창을 못 보는 게 1.4BPC,
T64는 exact copy + 유사도로 3.48까지 간다.

## counterfactual: far만 identity로 교체

| train | actual all | CF all | far gain |
|---:|---:|---:|---:|
| 1M | 4.998 | 3.647 | 1.35 |
| 10M | 4.097 | 2.987 | 1.11 |
| 30M | 3.830 | 2.806 | 1.02 |

| slope | actual | CF identity | T64 |
|---|---:|---:|---:|
| 1→10 | 0.901 | **0.660** | 1.301 |
| 10→30 | 0.267 | **0.181** | 0.341 |

**identity 천장을 줘도 기울기는 더 얕아진다.**
far는 1M부터 이미 0.31이라 1→10에 기여가 없고,
나머지 칸만 남아 aggregate slope가 T64에서 더 멀어진다.

## 결론

먼복사 갭은 “학습이 더 필요”가 아니라 **char 창 vs bit 창**
구조 문제다. identity pointer(TOKEN 금지)를 줘도
**기울기 목표는 못 이긴다** — T64처럼 스케일에 따라
먼복사 품질이 **올라가야** 하는데, flat oracle은 반대다.

포인터·ID 표 재탕 금지.
