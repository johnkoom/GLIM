# GLIM4-P continuous search — Cycle 312

## 주제

past GLIM span을 delete/substitute한 counterfactual prefix와 동일 future target의 loss 차이가 future-impacting Write와
semantic relation address를 직접 식별하는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  Cycle309는 supplied event/fluent가 있어야 하고 Cycle311 abduction은 hypothesis vocabulary를 만들지 못했다.

후보의 직접 메커니즘:
  I(i,t) = log p(y_t | x_<t) - log p(y_t | edit(span_i, x_<t))
  로 span i가 future target y_t에 미치는 model-relative effect를 측정해 Write/Credit한다.

가장 싼 반례:
  이미 학습된 predictor와 edit baseline이 필요하거나, retrospective attribution만 되고 online inverse Read가 없으면 닫는다.
```

## 실제 양성

고정된 predictor, future target과 deletion/substitution baseline이 주어지면 loss difference는 특정 과거 span occurrence가 그 모델의
future prediction에 미친 영향을 rank할 수 있다. 이는 retrospective predictive Credit와 pruning 진단으로는 유효하다.

## 결정적 경계

### 1. textual edit는 same-world semantic intervention이 아니다

span deletion은 문법·담화·분포를 동시에 깨뜨릴 수 있고 substitution 결과도 off-manifold일 수 있다. loss 변화는 semantic cause뿐 아니라
길이, 위치, fluency와 predictor 취약성을 함께 측정한다. GLIM legal branch replacement도 합법 문자열일 뿐 동일 세계의 controlled intervention이
아니다.

### 2. attribution은 predictor와 baseline의 산출물이다

`p(y_t|x)`가 없으면 influence score 자체가 없다. 이를 얻으려면 generic trained model, exact context table/ledger 또는 별도 symbolic program이
필요하다. 같은 span도 predictor와 replacement baseline에 따라 부호와 순위가 바뀐다. raw GLIM bit structure가 독립적으로 relation을 낳지 않는다.

### 3. retrospective target은 online Read route가 아니다

score는 실제 `y_t`가 관측된 뒤 계산된다. 미래 query를 아직 모르는 시점에 어느 span을 지속 기억하고 어느 semantic address로 쓸지 결정하지
못한다. prefix만으로 future-impacting router를 학습시키면 Cycle251의 prefix identifiability 문제로 돌아간다.

### 4. span effects는 비가법적이다

XOR처럼 두 spans가 함께 있을 때만 target을 결정하면 각 span의 단독 edit score는 0이거나 misleading할 수 있다. 정확한 interaction/Shapley
accounting은 일반적으로 subset 조합을 요구한다. n spans와 future targets를 전부 재평가하면 quadratic 이상이고 exact subset accounting은
exponential이며, gradient/attention 근사는 다시 vector predictor의 attribution이다.

### 5. occurrence influence는 persistent semantic identity가 아니다

높은 score는 한 occurrence가 한 target에 중요했다는 뜻이다. 동일 entity/relation/fluent의 여러 표면형을 묶는 address, effect polarity,
source/provenance와 query schema를 만들지 않는다. later context B가 추가되면 A의 attribution도 바뀌므로 independent segment summaries의
associative Compose도 성립하지 않는다.

### 6. GLIM ownership과 선행 실패

canonical GLIM code는 bijective하므로 TOKEN/byte도 동일 span deletion score를 계산할 수 있다. proper-part bit deletion이 illegal code를 만들면
legal replacement가 필요하지만 legality는 semantic causality가 아니다.

Cycle260은 이미 passive occurrence-level counterfactual 부재, query-side route 부재, shared law 필요와 Write/Compose/Read/Credit 실패를 판정했다.
Cycle28은 counterfactual credit가 verification rule일 뿐 새 State가 아님을, Cycle102는 self-mutation이 independent semantic intervention이
아님을 봉인했다. 따라서 이번 후보는 새 비동형 가설이 아니다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  trained predictor, raw prefixes, chosen edit baselines, span-target influence scores.

Write(address,value):
  observed future target에 대한 span occurrence importance만 기록한다.
  persistent semantic address/value birth는 FAIL.

Compose(S_A,S_B):
  B가 추가되면 A spans의 targets와 interaction scores가 바뀐다.
  independent fixed summary Compose는 FAIL.

Read(query,state):
  known target에 대한 retrospective attribution은 가능하다.
  unseen future query의 inverse relation route는 FAIL.

Credit:
  predictor-relative loss difference는 real diagnostic다.
  predictor/baseline 의존성과 off-manifold ambiguity가 남는다.

LegalOutput:
  GLIM legal edit는 만들 수 있으나 legal text edit가 semantic intervention은 아니다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM은 exact legal spans와 bit positions를 제공하지만 semantic do-operation을 제공하지 않는다.

형식 계약:
  model-relative attribution, causal identification, persistent relation memory를 분리한다.
  I(i,t)는 앞의 첫 항만 만족한다.

공학 경로:
  all-span all-target rescoring과 interaction subset 수를 센다.
  cheap approximation이 필요하면 그 predictor/attribution body의 generic 비용을 숨기지 않는다.

generic 부분:
  deletion/substitution attribution, perturbation importance, Shapley/influence analysis.

GLIM 고유분:
  edit 대상의 exact legal-bit span뿐이다. TOKEN/byte control도 같은 operation을 갖는다.
```

## 최종 판정

`BLOCKED_REPEAT__COUNTERFACTUAL_SPAN_DELETION_INFLUENCE_IS_RETROSPECTIVE_MODEL_ATTRIBUTION__GIVEN_A_TRAINED_PREDICTOR_A_KNOWN_FUTURE_TARGET_AND_A_CHOSEN_DELETE_OR_SUBSTITUTE_BASELINE_THE_LOSS_DIFFERENCE_CAN_RANK_PAST_SPANS_BY_MODEL_RELATIVE_PREDICTIVE_EFFECT_AND_SUPPLY_RETROSPECTIVE_CREDIT__THE_EDIT_IS_AN_OFF_MANIFOLD_TEXTUAL_PERTURBATION_NOT_A_SAME_WORLD_SEMANTIC_INTERVENTION__THE_SCORE_DEPENDS_ON_THE_PREDICTOR_AND_BASELINE_AND_REQUIRES_A_GENERIC_MODEL_OR_CONTEXT_LEDGER__THE_FUTURE_TARGET_IS_UNAVAILABLE_WHEN_THE_CAUSAL_READ_ROUTE_MUST_BE_CHOSEN_AND_TRAINING_A_PREFIX_ROUTER_RETURNS_TO_CYCLE251_PREFIX_IDENTIFIABILITY__SPAN_EFFECTS_ARE_NONADDITIVE_AND_EXACT_INTERACTION_OR_SHAPLEY_ACCOUNTING_REQUIRES_EXPONENTIAL_SUBSETS_OR_APPROXIMATION__RESCORING_ALL_SPAN_FUTURE_PAIRS_IS_QUADRATIC_OR_WORSE__AN_INFLUENTIAL_OCCURRENCE_IS_NOT_A_PERSISTENT_ENTITY_FLUENT_RELATION_ADDRESS__ATTRIBUTION_CHANGES_WHEN_LATER_CONTEXT_IS_APPENDED_SO_INDEPENDENT_SEGMENT_COMPOSE_FAILS__GLIM_CODE_DELETION_IS_TOKEN_SIMULABLE_AND_PROPER_PART_EDIT_LEGALITY_IS_NOT_SEMANTIC_CAUSALITY__CYCLE260_ALREADY_FAILED_WRITE_COMPOSE_READ_AND_CREDIT_FOR_THE_SAME_COUNTERFACTUAL_INFLUENCE_SIGNATURE__CYCLE28_AND_CYCLE102_SEAL_CREDIT_ONLY_AND_SELF_MUTATION_ROUTES__NO_NEW_GLIM_OWNED_INVARIANT__NO_READY_CANDIDATE`

상태는 `BLOCKED_REPEAT__CYCLE260_COUNTERFACTUAL_INFLUENCE_ROUTE__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 313

Cycle309의 exact current fluent map에 justification/dependency를 붙이는 truth-maintenance memory가 additions, contradictions와 retractions를
raw replay 없이 갱신하면서 분산 시냅스식 기억을 이루는지 감사한다. supplied propositions/rules, exponential environments, order-dependent
belief revision, growing provenance ledger, probability/Credit 부재 또는 TOKEN 동형이면 component 경계로 닫는다.
