# GLIM4-P 연속탐색 Cycle 228 — identity-free relation-type Aggregate 반복차단

날짜: 2026-08-30  
판정: `BLOCKED_REPEAT__RELATION_TYPE_AGGREGATE_IS_Z_ONLY_TIER_OR_CLASS_NGRAM`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 후보 약화

arbitrary occurrence identity를 찾지 않고, 현재 활성화된 CONDITION/CONTRAST/TOPIC/HONORIFIC 같은
relation type들의 count만 다음비트 prior에 쓴다.

```text
State = finite active relation types + type-conditioned next-bit counts
Read  = active type rows의 posterior Aggregate
```

## 기존 계열과 동일함

이 구조는 새 Gather가 아니다.

```text
Cycle94 type-only tier:
  작은 상태로 feature transition을 보존하나 same-type occurrence를 합친다.

Cycle108 Z-only:
  pair_id set을 sentence-wide feature로 뿌리고 미래 count를 평균했다.
  +0.000886 BPC, TRUE-SHUFFLE +0.0000207 BPC에 그쳤다.

Cycle160 class n-gram:
  g(word) class transition + class 안 emission count다.

Cycle218 relation-type route:
  correlative/connector type은 finite prior이고 arbitrary content를 전달하지 않는다.
```

CARO에서도 full content carry가 Z_ONLY보다 나빴지만, 이것은 Z_ONLY가 강한 predictor였다는 뜻이 아니다.
TRUE-Z_ONLY margin 자체가 `-0.000361 BPC`였고 전체 TRUE gain도 음수였다. content path가 불필요했다는
ablation이지 type prior가 local baseline을 이겼다는 양성이 아니다.

## 두-이력 반례와 충분조건

같은 relation type `z` 아래 다른 content `A,B`가 있고 다음 분포가 다르면

```text
p(next | z,A) != p(next | z,B)
```

type Aggregate는 둘을 같은 posterior로 섞는다. 손실이 없으려면 자연자료에서

```text
Y independent of occurrence/content given z and local context
```

가 성립해야 한다. 이 경우 `z`는 lossy sufficient state지만, 그것을 empirical future distribution으로
학습하면 predictive quotient/class model이고, 예외를 보존하면 다시 ledger다. Cycle16·89·94가 이미 닫았다.

## 여섯 메커니즘

```text
State:       finite relation-type flags + type-next count table
Write:       observable marker에서 type flag/count 갱신
Compose:     finite-state/stack transition + count sum
Read:        active type posterior Aggregate
Credit:      next-bit NLL
LegalOutput: GLIM-C legal normalize
```

형식은 완성되지만 `State`가 TSL/DFA/class n-gram이고 content-selective Gather가 없다.

## 판정

```text
맞음:
  relation type만으로도 좁은 문법 위치의 prior는 만들 수 있다.

틀림:
  identity를 버린 Aggregate가 과거 Z-only/type-tier와 다른 새 GLIM 알고리즘이다.
  CARO에서 content를 지웠을 때 덜 나빴다는 사실이 type-only 양성이다.

미확인:
  기존 봉인 결과와 다른 observable algebra로 high-mass sufficient relation state가 생기는지.
```

state 수, type 수, 평균법, marker 폭을 바꾸는 실험은 금지한다. 다음 탐색은 type posterior를 더 튜닝하지
않고, 장부 성공 자체에서 아직 안 쓴 exact 불변량이 있는지 다시 감사를 옮긴다.

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE16_PREDICTIVE_QUOTIENT_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE89_DISCRETE_CAUSAL_ABSTRACTION_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE94_TIER_IDENTITY_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE108_AIA_RAPI_IMPLEMENTATION_CONTRACT_AUDIT_2026-08-29.md`
- `GLIM4_P_CARO_1M_VERDICT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE160_MORPH_SEGMENTATION_COMMON_LOSS_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE218_CORRELATIVE_PAIR_VALUE_CARRIER_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE227_NATURAL_CONTENT_IDENTITY_WITNESS_CLOSURE_2026-08-30.md`
