# GLIM4-P continuous search — Cycle 300

## 주제

counterexample-guided abstraction refinement가 외부 equivalence teacher 없이 raw GLIM next-bit prediction error에서 compact symbolic state의 잘못된 merge를 찾아 필요한 predicate만 추가하고, full suffix ledger·vector 없이 의미 state를 자생시킬 수 있는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  Cycle 299의 작은 proof certificate에 들어갈 semantic state/equation을 raw sequence에서 생성하는 법.

후보의 직접 메커니즘:
  하나의 coarse symbolic state에서 시작하고, 현재 abstraction 때문에 생긴 prediction counterexample만
  분석해 최소 split predicate를 추가한다.

직접 측정값:
  predicate/state 성장률, future-law regret, exact/approximate Compose, relation Write/Read,
  TRUE 대 SHUFFLE/TOKEN split 재사용률과 BPC.

성공 시 달라지는 것:
  전체 history table을 미리 만들지 않고 실제로 필요한 distinction만 data-driven state로 생성한다.

범위 보존:
  verification 응용이 아니라 state birth·Credit·memory growth를 직접 감사한다.
```

## 성공 원리에서 유도한 최강 가설

```text
성공 원리 A:
  미래예측에 필요한 관측을 버리지 않고, 손실이 드러난 distinction만 보존한다.

성공 원리 B:
  LCC처럼 결과를 바꾸지 않거나 명시적으로 측정되는 오차만 허용하는 adaptive compression을 쓴다.

GLIM 근본 구조:
  legal choice event와 prefix-free parser state를 symbolic predicate의 primitive로 쓴다.

새 상태 불변량:
  같은 abstract state의 history들은 등록된 distinguishing continuation들에서 같은 predictive law를 가진다.

고유 예측:
  적은 GLIM-native predicate가 많은 history의 semantic distinction을 재사용해 state 수와 regret를 함께 줄인다.

가장 싼 반례:
  prediction error가 split 필요성만 보이고 compact split predicate는 trace identity·suffix·generic feature 중
  하나를 다시 요구하면 후보를 닫는다.
```

## 문헌상 실제 양성

원래 CEGAR는 coarse abstract model이 concrete model에는 없는 spurious counterexample path를 만들면, concrete transition relation으로 그 path의 실현 불가능성을 검사하고 abstraction을 분할한다.

- Clarke et al.은 shortest infeasible abstract prefix를 찾아 마지막 abstract state를 split한다. coarsest eliminating refinement를 찾는 문제는 NP-hard라 polynomial heuristic을 쓴다: https://web.stanford.edu/class/cs357/cegar.pdf
- MDP CEGAR도 concrete MDP와 temporal property가 먼저 주어진 뒤 invalid probabilistic counterexample을 생성·검증·refine한다: https://arxiv.org/abs/0807.1173
- POMDP 확장도 concrete POMDP state partition, finite-horizon safe-PCTL specification, model-checking counterexample path set을 전제로 quotient를 refine한다: https://arxiv.org/abs/1701.06209

따라서 **주어진 concrete semantics와 property 아래 필요한 state distinction만 점진적으로 추가하는 것**은 진짜 양성이다.

## 결정적 비동형 검사

### 1. prediction error는 spurious counterexample이 아니다

CEGAR counterexample은 abstract model에는 있지만 concrete transition system에는 없는 경로이므로 feasibility checker가 거짓임을 증명한다. 자연 말뭉치에서 관측된 다음 bit는 concrete behavior 자체다. 낮은 확률을 줬다는 사실은 abstraction merge, 표본 잡음, 희귀 사건, parameter underfit 중 무엇 때문인지 구별하지 않는다.

외부 teacher 없이 `P(.|h)`가 알려져 있지 않으므로 한 prediction error로 `h1,h2`를 반드시 split해야 한다는 exact certificate가 생기지 않는다.

### 2. error는 split 필요성을 알려도 split predicate를 주지 않는다

현재 abstraction을 `A:H -> Z`라 하자. 같은 state로 합쳐진 두 history가

`A(h1)=A(h2)`이지만 `P(.|h1) != P(.|h2)`

라면 새 predicate `r:H->{0,1}`가 `r(h1)!=r(h2)`를 만족해야 한다. 그러나 observed loss는 그런 `r`를 유일하게 정하지 않는다.

```text
r = exact history/occurrence identity  -> trace·suffix ledger
r = suffix/prefix language test       -> CSSR·CTW·decision tree·automata learning
r = set of distinguishing futures     -> PSR/test-probability state
r = searched Boolean/program rule     -> program synthesis·BDD/rule bank
r = learned latent feature            -> generic vector/RNN/body
r = GLIM choice/part predicate         -> orthographic state; nonlocal semantic ownership 미증명
r = supplied entity/role label         -> external teacher
```

### 3. raw-loss state splitting은 CSSR 반복이다

CSSR은 discrete sequence에서 suffix history의 next-symbol distribution이 기존 state와 유의하게 다르면 state를 split하고 deterministic transition을 만든다. 고정 HMM 구조 없이 architecture를 자료에서 추론하는 실제 양성이지만, finite causal-state·stationarity·sufficient data를 가정하고 suffix-count tree를 쓴다: https://arxiv.org/abs/cs/0406011

즉 CEGAR를 prediction error에 맞춰 가장 강하게 바꾸면 Cycle 89/114의 causal-state splitting reconstruction이다. exact 완료점은 모든 future law가 같은 history의 predictive right congruence이고, approximate 완료점은 predictive rate-distortion이다.

### 4. state refinement는 relation memory가 아니다

split state는 current history가 어느 next-law class인지 말한다. 여러 과거 occurrence의 address와 value를 분리해 보존하거나 현재 query로 임의 relation을 선택하지 않는다. 이를 위해 register·posting·episodic value store를 붙이면 별도 ledger가 돌아온다.

### 5. refinement와 segment Compose 충돌

새 predicate가 추가되면 과거 abstract count와 transition을 새 partition으로 재배치해야 한다. raw histories를 보존하지 않았다면 exact repartition이 불가능하고, 보존하면 replay ledger다.

또한 `B`의 abstract state evolution은 `A`의 incoming state와 현재 predicate set에 의존한다. `S(A++B)=Compose(S_A,S_B)`를 얻으려면 B를 모든 possible incoming state에 대한 transformer로 저장하거나 replay해야 한다. CEGAR partition 자체는 segment summary algebra를 주지 않는다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  predicate partition ID + per-state next-bit/transition counts + predicate/rule bank.
  distinction 수와 함께 성장하고 일반 boundedness가 없다.

Write(address,value):
  history를 현재 predicate class에 배정해 count를 쓴다.
  arbitrary relation address와 content를 분리해 쓰지 않는다.

Compose(S_A,S_B):
  fixed partition·finite automaton이면 transition transformer composition이 가능하다.
  adaptive split 뒤에는 replay 또는 incoming-state별 table이 필요하다.

Read(query,state):
  current class의 next-bit distribution을 읽는다.
  query-selected past relation read가 아니다.

Credit:
  prediction residual은 insufficient abstraction의 통계적 신호가 될 수 있다.
  compact split predicate를 생성하는 정보는 suffix test, rule search, latent learner 또는 teacher에서 온다.

LegalOutput:
  GLIM-C가 legal joint normalization을 보장한다. refinement의 의미 state와 별개다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM parser state와 choice event는 exact local predicate다.
  natural nonlocal semantic split을 공급하지 않는다.

형식 계약:
  exact refinement limit는 predictive right congruence이고 adaptive split은 과거 state 재배치를 요구한다.

공학 경로:
  실제 distinction이 적으면 coarse-to-fine 탐색은 state를 절약할 수 있다.
  그러나 suffix counts, replay, irregular branching, predicate evaluation 비용을 포함해야 한다.

generic 부분:
  CEGAR, predicate abstraction, CSSR, CTW, PSR, decision tree, automata learning.

GLIM 고유분:
  legal parser/choice predicate뿐이다. full canonical code는 TOKEN ID와 bijective라 같은 refinement를 모사할 수 있다.

미확인 주장:
  GLIM proper-part predicate가 natural nonlocal split을 controls보다 적은 rule로 만들며 >=0.03 BPC를 소유한다.
```

## 최종 판정

`NEW_COUNTEREXAMPLE_GUIDED_PREDICTIVE_REFINEMENT_BOUND__CEGAR_CAN_KEEP_A_VERIFICATION_ABSTRACTION_SMALL_BY_SPLITTING_ONLY_STATES_IMPLICATED_BY_SPURIOUS_ABSTRACT_COUNTEREXAMPLES_WHEN_A_CONCRETE_TRANSITION_SYSTEM_PROPERTY_AND_FEASIBILITY_CHECKER_ARE_GIVEN__THIS_IS_A_REAL_ERROR_DIRECTED_STATE_REFINEMENT_POSITIVE__AN_OBSERVED_LANGUAGE_TOKEN_IS_A_REAL_STOCHASTIC_EVENT_NOT_AN_INFEASIBLE_TRACE_AND_LOW_PREDICTIVE_PROBABILITY_DOES_NOT_IDENTIFY_ABSTRACTION_ERROR_VERSUS_RARITY_OR_PARAMETER_UNDERFIT__LOSS_CAN_SIGNAL_THAT_A_MERGE_IS_BAD_BUT_DOES_NOT_SUPPLY_A_COMPACT_HISTORY_PREDICATE_THAT_SEPARATES_THE_HISTORIES__TRACE_ID_PREDICATES_CREATE_A_LEDGER_SUFFIX_PREDICATES_REDUCE_TO_CSSR_CTW_OR_DECISION_TREES_DISTINGUISHING_FUTURE_TESTS_REDUCE_TO_PSR_PROGRAM_PREDICATES_REQUIRE_SEARCH_AND_LATENT_PREDICATES_RESTORE_A_GENERIC_VECTOR_BODY__THE_STRONGEST_PASSIVE_NEXT_LOSS_VERSION_IS_EXACTLY_CAUSAL_STATE_SPLITTING_AND_ITS_LIMIT_IS_THE_SEALED_PREDICTIVE_RIGHT_CONGRUENCE__THE_ABSTRACT_STATE_READS_ONLY_A_NEXT_LAW_AND_DOES_NOT_PRESERVE_ADDRESS_VALUE_OCCURRENCE_RELATIONS_OR_QUERY_SELECTIVE_PAST_VALUES__ADAPTIVE_SPLITS_REQUIRE_RAW_REPLAY_OR_RETROACTIVE_LEDGER_REPARTITION_AND_DO_NOT_PROVIDE_SEQUENTIAL_SEGMENT_COMPOSE__GLIM_COMPILER_PREDICATES_ARE_ORTHOGRAPHIC_AND_FULL_CODE_REFINEMENT_IS_TOKEN_SIMULABLE__NO_NEW_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE`

상태는 `BLOCKED_REPEAT__CEGAR_REQUIRES_CONCRETE_MODEL_PROPERTY_OR_REDUCES_TO_CSSR_PREDICTIVE_QUOTIENT`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 301

Craig interpolation·proof-derived predicate abstraction을 감사한다. CEGAR가 split predicate를 휴리스틱으로 찾는 대신, GLIM executable grammar와 future-law contradiction의 proof에서 필요한 shared predicate를 자동 추출할 수 있다면 Cycle 300의 predicate-birth 공백을 메울 수 있다.

다음이면 즉시 닫는다.

- unsatisfiable proof가 GLIM legal/illegal bitstring만 구별하면 compiler 반복이다.
- natural prediction error가 contradiction이 아니라 stochastic feasible event면 interpolant 전제가 없다.
- formula vocabulary가 semantic relation predicates를 미리 포함하면 supplied schema다.
- learned differentiable predicate면 vector/body다.
- proof trace나 exception을 occurrence별 저장하면 ledger다.
