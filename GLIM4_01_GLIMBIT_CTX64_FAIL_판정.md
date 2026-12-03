# GLIM4-01 GLIM-bit ctx64 — hyp 95 판정

날짜: 2026-09-03
가설: 95 `GLIMBIT_CTX64_UNLOCK`
판정: **SEALED_FAIL** / `GOAL_NOT_ACHIEVED`

## 실측 (seed 40201, far-heldout, 동일 캐시)

| train | TRUE | SHUFFLE | TOKEN | T64 sheet |
|---:|---:|---:|---:|---:|
| 1M | 5.3971 | 5.4276 | 6.1363 | 5.2907 |
| 10M | 3.9871 | 4.0194 | 5.7582 | 3.9898 |
| 30M | 3.6669 | 3.6396 | 5.6463 | 3.6492 |

## 기울기

| 구간 | TRUE drop | T64 drop | 결과 |
|---|---:|---:|---|
| 1→10 | **1.410** | 1.301 | **이김** (+0.109) |
| 10→30 | 0.320 | 0.341 | **짐** (−0.020) |

## 소유권

- 1M·10M: TRUE < SHUFFLE·TOKEN 통과
- **30M: SHUFFLE 3.640 < TRUE 3.667** → 소유권 붕괴
- TOKEN은 전 구간 크게 짐 → 비트 기하 자체는 초·중반에 쓰임

## 깨진 필요조건

1. 양쪽 기울기 동시 승리 (10→30 부족 0.020)
2. 1/10/30M 전부 TRUE 최우수 (30M SHUFFLE 역전)

## 해석

창64 채널은 1→10을 실제로 열었다 (가설 방향은 맞음).
후반 10→30과 30M 소유권은 동결 비트 코드북+bit_proj만으로
T64 문자 임베딩 경로를 못 이긴다. SHUFFLE이 30M에서 앞선 건
빈도빈 치환도 TF 본체 학습에 흡수되고, TRUE 기하가 후반에
이득을 못 남긴다는 뜻.

## 봉인

hyp 95 몸(동결 58비트 코드북 + matched TF) 재탕·시드만 바꾸기·
LR/폭 튜닝 자동 재실행 금지. 산출 JSON 유지.

산출:
- `GLIM4_01_GLIMBIT_TRUE_SEED40201_FAR_30M.json`
- `GLIM4_01_GLIMBIT_SHUFFLE_SEED40201_FAR_30M.json`
- `GLIM4_01_GLIMBIT_TOKEN_SEED40201_FAR_30M.json`
- `GLIM4_01_GLIMBIT_SLOPE_VERDICT.json`
