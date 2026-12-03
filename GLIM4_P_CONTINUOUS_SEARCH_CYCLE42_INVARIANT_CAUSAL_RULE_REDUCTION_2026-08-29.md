# GLIM4-P 연속 이론탐색 42차 — 다중환경 불변규칙 환원

작성일: 2026-08-29  
상태: `CYCLE_42_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_42
```

## 후보

말뭉치를 domain/time/source 환경으로 나누고 모든 환경에서 conditional prediction이 유지되는
GLIM Boolean relation rule만 CBPD의 persistent rule bank에 남긴다.

```text
State:       per-context GLIM proof graph + invariant rule bank
Write:       invariant rule이 만든 ordered relation edge
Compose:     proof-graph saturation closure
Read:        legal branch proof conditioning
Credit:      worst-environment NLL + invariance test + MDL
LegalOutput: GLIM-C
```

## 문헌상 양성점

Invariant Causal Set Covering Machine은 여러 환경과 binary feature/target이 주어졌을 때
conjunction/disjunction rule의 spurious association을 피하고 causal parent를 식별하는 조건을
제시한다. 불변성은 rule 선택의 좋은 반과적 필터가 될 수 있다.

## 환원

1. 방법은 feature, target, environment가 이미 정의됐다고 가정한다.
2. raw GLIM에서 어느 span이 entity/event이고 어느 두 occurrence가 relation 후보인지 만들지 않는다.
3. 자연 corpus의 source/time split은 intervention 보장이 없어 invariance 자체가 causal address를
   증명하지 않는다.
4. CBPD는 single-environment MDL에서도 양의 natural Predict template를 하나도 선택하지 못했다.
   환경별 안정성은 없는 gain을 새로 만들지 않고 기존 후보를 더 거르는 조건이다.
5. rule feature를 넓히면 Boolean/program search, latent encoder를 쓰면 vector relation extractor다.

## 판정

`USEFUL_CREDIT_FILTER__DOES_NOT_CREATE_STATE_OR_ADDRESS_BIRTH`

새 비동형 State 없이 loss/regularizer만 바꾸는 실험은 열지 않는다. 향후 실제 State 후보가
나오면 robustness gate로만 보존한다.

## 문헌

- Invariant Causal Set Covering Machine:
  https://openreview.net/forum?id=slquR2A8rA
- Invariant Causal Prediction for Block MDPs:
  https://proceedings.mlr.press/v119/zhang20t.html

## 로컬 근거

- `GLIM4_P_CBPD_1_10_50_VERDICT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE28_COUNTERFACTUAL_OWNERSHIP_TRAINING_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE40_ADDRESS_BIRTH_TRILEMMA_2026-08-29.md`

