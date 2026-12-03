# GLIM4-P continuous search — Cycle 311

## 주제

abductive Event Calculus·minimal-change explanation이 직접 관측되는 fluent-value checkpoints 사이를 설명하는 최소
initiation/termination event set을 역으로 추론해 residual threshold 없이 sparse events를 birth할 수 있는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  Cycle309의 sparse fluent memory에는 event가 필요하고 Cycle310 residual은 event effect를 식별하지 못했다.

후보의 직접 메커니즘:
  observations O, Event Calculus theory T, abducible events H에서
  T union E entails O를 만족하는 최소 E subset H를 찾아 missing changes로 Write한다.

직접 측정값:
  candidate event/predicate vocabulary bits, minimal explanation count/ambiguity, search cost,
  later-observation revision bytes, Compose disagreement, current query accuracy, TRUE/SHUFFLE/TOKEN.

성공 시 달라지는 것:
  prediction surprise가 아니라 temporal consistency와 inertia에서 sparse event를 역산한다.

범위 보존:
  supplied-domain explanation과 raw GLIM semantic primitive birth를 분리한다.
```

## 성공 원리에서 유도한 최강 가설

```text
검증된 성공 원리 A:
  Cycle309의 inertia는 unchanged intervals를 exact하게 제거한다.

검증된 성공 원리 B:
  LCC처럼 결과 보존 constraint로 삭제·압축의 합법성을 판정한다.

사용하는 GLIM 근본 구조:
  ordered legal event clock과 exact raw evidence spans.

새 상태 불변량 후보:
  observed temporal checkpoints를 만족하는 cardinality/description-minimal event explanation.

고유 예측:
  GLIM structural observations 사이의 최소 event program이 controls보다 짧고 current fluent state를 exact 예측한다.

가장 싼 반례:
  서로 다른 event sets가 같은 최소비용으로 observations를 설명하거나,
  observation/predicate/effect vocabulary가 외부 공급이면 complete birth로 승격하지 않는다.
```

## 문헌상 실제 양성

logic-based abduction은 theory `T`, observations `O`, abducible hypotheses `H`가 주어졌을 때

```text
E subset H
T union E entails O
T union E is consistent
```

를 만족하는 explanation `E`를 찾는다. subset/cardinality/weight minimality로 불필요한 hypotheses를 줄일 수 있다.
Abductive Event Calculus는 temporal database와 incomplete event narratives에 이를 적용해 관측된 fluent intervals를 설명하는
missing events/initial conditions를 추론할 수 있다.

- Van Belleghem·Denecker·De Schreye, *The Abductive Event Calculus as a General Framework for Temporal Databases*:
  https://doi.org/10.1007/BFb0013995
- Eiter·Gottlob, *The Complexity of Logic-Based Abduction*:
  https://doi.org/10.1145/200836.200838
- Lin·You, *Abduction in Logic Programming: A New Definition and an Abductive Procedure Based on Rewriting*:
  https://doi.org/10.1016/S0004-3702(02)00227-8

따라서 fluent checkpoints와 effect law가 supplied이고 occasional observation만 있는 경우, every time point를 저장하지 않고도
inertia 위반을 설명하는 sparse event set을 만드는 것은 real nonvector inverse-reasoning positive다.

## 결정적 경계

### 1. abduction은 hypothesis vocabulary를 발명하지 않는다

abduction이 선택하는 것은 `H`에 이미 들어 있는 hypotheses다. raw GLIM bitstream에서 무엇이 fluent observation이고,
어떤 substring/span이 event candidate이며, 어떤 effect rule이 가능한지 정해야 search가 시작된다.

```text
surface pattern candidates -> spanner/pattern bank
all substrings/occurrences  -> combinatorial occurrence ledger
learned symbolic rules      -> ILP/RAPI/program synthesis
latent learned factors      -> HMM/PSR/vector body
human predicates/rules      -> supplied schema
```

`최소 설명을 고른다`는 selection rule이지 address/value/query vocabulary birth가 아니다.

### 2. 최소 explanation은 유일하거나 참일 필요가 없다

`F`가 t0에서 false, t2에서 true라는 observation만 있다고 하자. theory가 허용하면 다음이 모두 한 사건 explanation이다.

```text
Happens(e1,t1), Initiates(e1,F)
Happens(e2,t1), Initiates(e2,F)
Initially(F) 또는 observation error/revision hypothesis
```

cardinality가 모두 1이면 minimum-event criterion은 구별하지 못한다. subset-minimal explanations도 여러 개일 수 있다.
cost/prior를 넣으면 그 prior가 구별을 공급한다. `F`와 `not-F`, initiate와 terminate의 complement symmetry도 Cycle310처럼 남는다.

따라서 sparse explanation은 Occam bias이지 semantic truth certificate가 아니다.

### 3. later observations가 earlier explanation을 바꾼다

A까지의 observation에 대한 최소 explanation `E_A`가 B observation이 추가된 뒤 global minimum `E_AB`의 부분집합이라는 보장은 없다.
초기에는 event `e1` 하나가 최선이었다가 later contradiction을 함께 설명하는 event `e2` 하나가 더 짧아져 `e1`을 철회할 수 있다.

```text
MinExplain(A ++ B) != Compose(MinExplain(A), MinExplain(B))
```

를 일반적으로 피할 수 없다. exact online Compose를 원하면 모든 아직 가능한 explanations, dependency/provenance와 costs를
보존하거나 raw observations를 replay해야 한다. 하나의 winner만 남기면 future query에서 필요한 alternative를 잃는다.

### 4. explanation family는 장부 또는 고비용 search가 된다

N개의 independent ambiguous checkpoint가 각각 두 event explanations를 허용하면 minimal explanation은 `2^N`개다.
compact BDD/circuit으로 공유될 때도 base choices와 constraints는 남고 irregular coupling에서는 circuit이 커질 수 있다.

logic-based abduction의 existence/relevance/necessity/minimality 문제는 일반 propositional/logic-program settings에서 polynomial
hierarchy의 높은 복잡도까지 올라간다. restricted Horn/acyclic domains는 싸지만 그 restriction이 supplied law다.

### 5. current state와 historical truth의 tradeoff는 그대로다

유일하게 확정된 events만 commit하면 sparse current state를 만들 수 있지만 ambiguous event의 provenance를 버린다. 모든 candidate와
source를 보존하면 exact query는 가능하지만 event/proof ledger가 자란다. delayed correction은 past intervals와 derived fluents를
재계산해야 한다.

abduction은 Cycle309의 current-only memory positive를 이용할 수 있지만 general source/why/history query를 공짜로 회복하지 않는다.

### 6. probability와 predictive Credit가 자동으로 생기지 않는다

minimal explanations의 set semantics는 normalized next-choice distribution이 아니다. event costs, priors와 likelihood를 공급하면
weighted/probabilistic abduction이 되지만 weights/rules learning과 explanation summation이 추가된다.

future GLIM error는 candidate explanation의 predictive utility를 평가할 수 있으나 correct event/predicate family가 `H`에 없으면
새 hypothesis를 만들어 주지 않는다. hypothesis generation을 열면 ILP/RAPI search다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  supplied Event Calculus theory, abducible event vocabulary, observations,
  minimal explanation set/circuit, active fluent state와 provenance.

Write(address,value):
  chosen event hypothesis를 supplied fluent address에 initiate/terminate delta로 쓴다.
  raw predicate/entity/event address birth는 없다.

Compose(S_A,S_B):
  fixed committed event logs는 union/time order가 가능하다.
  global minimal explanation은 later evidence로 earlier choices가 바뀌어 independent associative Compose가 아니다.

Read(query,state):
  supplied fluent/history query를 credulous/skeptical/min-cost semantics로 답할 수 있다.
  query schema 자체는 외부다.

Credit:
  consistency, minimality와 supplied costs가 explanations를 rank한다.
  raw next-loss는 missing event vocabulary/effect law를 만들지 않는다.

LegalOutput:
  explanation-derived current fluent evidence를 GLIM-C legal branch distribution에 별도 결합해야 한다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM ordered legal spans는 evidence carrier가 될 수 있다.
  canonical code가 semantic fluent/effect vocabulary를 제공하지 않는다.

형식 계약:
  explanation existence, uniqueness, minimality와 predictive correctness를 분리한다.
  online local minimum과 global prefix minimum의 composition은 일반적으로 성립하지 않는다.

공학 경로:
  sparse deterministic domain에서는 event count를 줄일 수 있다.
  ambiguous explanations, SAT/ASP/ILP search, provenance and replay cost를 모두 센다.

generic 부분:
  abductive logic programming, Event Calculus, ASP/SAT, minimal explanation, probabilistic abduction.

GLIM 고유분:
  legal clock/evidence representation뿐이다. TOKEN도 동일 predicates와 theory를 실행할 수 있다.

미확인 주장:
  raw canonical GLIM structural observations가 controls보다 작은 unique semantic explanation vocabulary를 자생시킨다.
```

## 전체 실패사 환원

abduction은 residual boundary gate와 달리 theory-consistency에서 missing events를 역산하므로 Cycle310과 비동형이다.
그러나 theory/hypothesis vocabulary가 supplied이고 explanation을 data에서 학습시키면 다음으로 환원된다.

```text
fixed rule execution       -> Event Calculus/Datalog executor
enumerated hypotheses      -> candidate event ledger
learned event rules        -> ILP/RAPI/program search
all alternatives/proofs    -> provenance circuit/BDD
one committed explanation  -> lossy current-state guess
```

따라서 useful reasoning component는 맞지만 raw GLIM semantic birth의 완성 후보는 아니다.

## 최종 판정

`NEW_ABDUCTIVE_EVENT_CALCULUS_BOUND__GIVEN_A_SUPPLIED_TEMPORAL_THEORY_FLUENT_AND_EVENT_VOCABULARY_EFFECT_RULES_ABDUCIBLE_HYPOTHESES_AND_FLUENT_OBSERVATIONS_ABDUCTION_CAN_INFER_A_SUBSET_CARDINALITY_OR_WEIGHT_MINIMAL_SET_OF_MISSING_INITIATION_OR_TERMINATION_EVENTS_WHOSE_EVENT_CALCULUS_CONSEQUENCES_EXPLAIN_THE_OBSERVATIONS__THIS_IS_A_REAL_NONVECTOR_INVERSE_REASONING_AND_SPARSE_EVENT_COMPLETION_POSITIVE_THAT_DOES_NOT_USE_PREDICTION_SURPRISE__ABDUCTION_SELECTS_FROM_THE_HYPOTHESIS_VOCABULARY_BUT_DOES_NOT_CREATE_SEMANTIC_PREDICATES_ENTITY_IDENTITIES_EVENT_TYPES_EFFECT_RULES_OR_QUERY_SCHEMAS_FROM_RAW_GLIM_BITS__MINIMAL_EXPLANATIONS_NEED_NOT_BE_UNIQUE_OR_TRUE_AND_MULTIPLE_EVENT_SETS_CAN_HAVE_EQUAL_CARDINALITY_OR_COST_WHILE_FLUENT_COMPLEMENT_AND_EFFECT_POLARITY_SYMMETRY_REMAINS__LATER_OBSERVATIONS_CAN_REPLACE_EARLIER_MINIMAL_EXPLANATIONS_SO_GLOBAL_MINEXPLAIN_OF_A_CONCAT_B_IS_NOT_THE_COMPOSITION_OF_INDEPENDENT_PREFIX_EXPLANATIONS__EXACT_ONLINE_REASONING_REQUIRES_ALTERNATIVE_EXPLANATION_PROVENANCE_DEPENDENCIES_OR_RAW_REPLAY_AND_N_INDEPENDENT_BINARY_AMBIGUITIES_CAN_YIELD_TWO_TO_THE_N_MINIMAL_EXPLANATIONS__GENERAL_LOGIC_BASED_ABDUCTION_HAS_HIGH_POLYNOMIAL_HIERARCHY_COMPLEXITY_WHILE_TRACTABLE_RESTRICTIONS_ARE_SUPPLIED_DOMAIN_LAWS__MINIMALITY_DOES_NOT_SUPPLY_NORMALIZED_NEXTCHOICE_PROBABILITIES_OR_PREDICTIVE_CREDIT_AND_HYPOTHESIS_GENERATION_REDUCES_TO_ILP_RAPI_PROGRAM_SEARCH__GLIM_C_SUPPLIES_ONLY_THE_LEGAL_ORDERED_EVIDENCE_CLOCK_AND_TOKEN_CAN_RUN_THE_SAME_THEORY__USEFUL_SUPPLIED_REASONING_COMPONENT_ONLY__NO_RAW_ADDRESS_VALUE_QUERY_BIRTH__NO_READY_CANDIDATE`

상태는 `NEW_SPARSE_EVENT_COMPLETION_POSITIVE__SUPPLIED_HYPOTHESES_AND_NONCOMPOSITIONAL_AMBIGUITY__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 312

past GLIM span을 delete/substitute한 counterfactual prefix와 동일 future target의 loss 차이로 causal predictive influence를 직접
측정해, residual timing이나 supplied event explanation 대신 future-impacting writes를 고르는지 감사한다. intervention이 off-manifold이고
predictor/vector teacher가 필요하거나, O(n^2) span re-evaluation, attribution nonadditivity, semantic identity 부재, TOKEN 동형 또는
Cycle175 forward scoring 경계로 환원되면 닫는다.
