# GLIM4-01 hyp 96 emb+bit residual — 판정

날짜: 2026-09-03
판정: **SEALED_FAIL** / `GOAL_NOT_ACHIEVED`

## 실측 seed 40301

| train | TRUE | SHUFFLE | TOKEN | T64 |
|---:|---:|---:|---:|---:|
| 1M | 5.2913 | (see JSON) | (see JSON) | 5.2907 |
| 10M | 3.9810 | 3.9900 | 3.9617 | 3.9898 |
| 30M | 3.6602 | 3.6790 | **3.6571** | 3.6492 |

1→10 **1.310 > 1.301** (겨우 이김). 10→30 **0.321 < 0.341** (부족 0.020).
30M TOKEN < TRUE → 소유권 붕괴. 학습 emb가 비트 잔차를 삼킴.

## 봉인

hyp 96 재탕 금지. JSON: `GLIM4_01_GLIMBIT_EMB_SLOPE_VERDICT.json`
