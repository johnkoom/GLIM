# GLIM4-P 연속탐색 Cycle 181 — A 동조건 스케일 생존성 감사

작성일: 2026-08-30  
판정: `A_SURVIVES_LOW_DATA_ONLY__LOSES_T64_FROM_10M_AND_CANNOT_REACH_50M_GOAL_ALONE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 권위 대조

같은 고정 1,024 위치의 GLIM4-01 projected BPC와 matched T64 Transformer 2시드 평균이다.

| 학습 문자 | GLIM4-01 장부 | T64 | GLIM-T64 | 판정 |
|---:|---:|---:|---:|---|
| 1M | `4.982767` | `5.312048` | `-0.329281` | GLIM 승 |
| 10M | `4.204930` | `3.977191` | `+0.227738` | T64 승 |
| 40M | `3.824234` | `3.492495` | `+0.331739` | T64 승 |

별도 far-heldout 100M에서도 GLIM4-01 `3.682599`, T64 `3.245217`로 T64가
`0.437382 BPC` 우수했다.

```text
10M -> 100M slope
GLIM4-01  -0.419428 BPC/log10(chars)
T64       -0.746757 BPC/log10(chars)
```

50M 직접 측정은 없으므로 정확한 50M 격차는 미확인이다. 그러나 10M·40M·100M에서 모두 T64가
이기고 후반 기울기도 더 가파르므로, A 단독이 50M에서 역전할 근거는 없다.

## 원인

```text
A/LCC:
  관측된 local suffix를 정확히 저장해 저데이터에서 빠르게 강해진다.
  데이터가 늘면 row와 저장량이 계속 증가하지만, 저장되지 않은 장거리 관계를 조립하지 않는다.

T64:
  parameter는 고정되지만 attention의 token별 관계 읽기가 데이터와 함께 개선된다.
```

LCC는 A의 저장 낭비를 줄였을 뿐 예측함수를 바꾸지 않으므로 이 기울기 문제를 고치지 않는다.
SSD/mmap 외장화도 저장 위치만 바꾼다. MTT는 LegalOutput만 바꾸므로 nonlocal State/Read를
추가하지 않는다.

## 판정

```text
맞음:
  A는 1M 저데이터 predictor로는 실제로 T64를 이겼다.

틀림:
  큰 장부를 허용하면 10M~50M Transformer 경쟁까지 해결된다.

미확인:
  50M 정확한 BPC·storage·latency.
```

A를 택하면 목표는 `1M 저데이터·작은 trainable parameter·큰 외장상태 허용`으로 한정된다.
원래 1M→10M→50M Transformer 경쟁 목표를 유지하려면 A에 없는 장거리 관계 State/Read가
필요하며, 그것이 바로 실패 중인 B의 병목이다.

## 근거

- `GLIM4_01_TRANSFORMER_MATCHED_SCALING_RESULTS_V2.json`
- `GLIM4_01_TRANSFORMER_FAR_HELDOUT_100M_RESULTS.json`
- `GLIM4_LCC_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE180_A_PATH_RESIDUAL_SPACE_AUDIT_2026-08-30.md`

