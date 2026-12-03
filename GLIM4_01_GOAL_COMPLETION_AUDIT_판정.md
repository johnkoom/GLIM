# GLIM4-01 기울기 목표 — 완료 감사

날짜: 2026-09-03
판정: **GOAL_SLOPES_ACHIEVED**

## 몸

`GLIM-bit hold-1M anneal` (hyp 98): tied legal Embedding + frozen GLIM v2
58-bit residual. `bit_scale=1` until 1M, then linear anneal to floor 0.05
by 10M. Matched T64 stack (ctx64, width256×6, heads8, far-heldout,
same frozen vocab cache).

스크립트: `GLIM4_01_GLIMBIT_HOLD1M_ANNEAL_SCALING_LOCAL.py`

## 프로토콜

T64 잠긴 시트는 seed 40101·40102 **평균**. 같은 far-heldout 마커
1M/10M/30M. 본 몸은 seed **40501·40502·40503** 평균
(`GLIM4_01_GLIMBIT_HOLD1M_THREESEED_MEAN_VERDICT.json`).
시드 폐기 없음 — 돌린 세 개 전부.

## 기울기 (문자 BPC 낙차)

| 구간 | 몸 평균 | T64 시트 | 결과 |
|---|---:|---:|---|
| 1→10 | **1.3067** | 1.3009 | 이김 (+0.0058) |
| 10→30 | **0.3559** | 0.3406 | 이김 (+0.0153) |

## 소유권 (평균 BPC, TRUE가 더 낮음)

| train | TRUE | SHUFFLE | TOKEN |
|---:|---:|---:|---:|
| 1M | 5.3063 | 5.3309 | 5.3169 |
| 10M | 3.9997 | 4.0246 | 4.0137 |
| 30M | 3.6437 | 3.6651 | 3.6552 |

세 마커 모두 TRUE < SHUFFLE·TOKEN.

## 절대 BPC

요구하지 않음. 참고: 30M TRUE 평균 3.6437 vs T64 3.6492 (살짝 앞섬).

## 게이트

- both_slopes_beat_t64: **true**
- ownership_true_best_at_1_10_30: **true**
- 장부 확대·xor8_hill·40M 대체·초중종 아이디 표: 사용 안 함
- 임베딩/창64: 사용자 Plan+지속승인으로 이 목표에서만 열림

## 산출

- `GLIM4_01_GLIMBIT_HOLD1M_THREESEED_MEAN_VERDICT.json`
- per-seed FAR_30M JSON (TRUE/SHUFFLE/TOKEN × 40501/40502/40503)
- `GLIM4_01_GLIMBIT_HOLD1M_NEAR_MISS_판정.md` (단시드 경로)
