# GLIM4-P continuous search — Cycle 321

## 주제

Tsetlin Machine(TM)의 finite-state clause learning이 raw GLIM bit literals에서 vector embedding과 explicit program enumeration 없이
high-mass predictive predicates를 birth하고 Cycle317의 dynamic semantic memory controller가 될 수 있는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  DRT->Event Calculus->TMS->GLIM-C stack은 형식상 있으나 raw bits에서 constructors/rules를 birth하는 학습기가 없다.

후보의 직접 메커니즘:
  각 clause-literal pair의 finite-state Tsetlin automaton이 raw bit literal을 include/exclude하고,
  observed next legal choice의 local reward/penalty로 conjunctive predictive clauses를 학습한다.

직접 측정값:
  clauses/literals/automata states, clause activation mass, next-choice BPC/calibration,
  nonlocal affected mass, dynamic binding accuracy, throughput/memory/energy, TRUE/SHUFFLE/TOKEN.

성공 시 달라지는 것:
  finite fixed literal language 안에서 global enumerative synthesis 없이 interpretable Boolean predicates가 자생한다.

범위 보존:
  static clause/law learning과 dynamic address-value memory/control을 분리한다.
```

## 문헌에서 확인된 실제 양성

original TM은 fixed binary input literals와 their negations 중 무엇을 conjunctive clause에 include/exclude할지 각 finite-state Tsetlin
automaton이 reward/penalty로 학습한다. inputs, patterns와 outputs가 bits이고 inference/learning이 bit manipulation으로 구현된다.

- Ole-Christoffer Granmo, *The Tsetlin Machine — A Game Theoretic Bandit Driven Approach to Optimal Pattern Recognition with Propositional Logic*:
  https://arxiv.org/abs/1804.01508

TM autoencoder는 word-presence binary variables에서 self-supervised target word를 logical clauses로 나타내는 logical word representation을
학습했고 EACL Findings 2024에서 여러 classification tasks에서 GloVe를 능가했다고 보고했다.

- Bhattarai et al., *Tsetlin Machine Embedding: Representing Words Using Logical Expressions*:
  https://aclanthology.org/2024.findings-eacl.103/

Relational TM은 supplied relations, variables와 constants를 first-order/Herbrand representation으로 확장해 Horn clauses를 학습하며 closed-domain
QA에서 더 compact한 rule base와 높은 task accuracy를 보고했다.

- Saha et al., *A Relational Tsetlin Machine with Applications to Natural Language Understanding*:
  https://doi.org/10.1007/s10844-021-00682-5

TM용 ASIC/FPGA 연구도 finite-state clause logic의 bitwise parallel hardware 가능성을 실제 synthesis/measurement로 보였다.

- Shafik et al., *Learning Automata Based Energy-Efficient AI Hardware Design for IoT Applications*:
  https://doi.org/10.1098/rsta.2019.0593

따라서 다음 좁은 양성은 맞다.

> fixed finite binary feature vocabulary와 immediate supervised/self-supervised target이 있으면, TM은 dense embedding과 full clause
> enumeration 없이 explicit conjunctive predicates를 distributed finite-state local updates로 학습할 수 있다.

이는 Cycle101의 `neural encoder / supplied schema / explicit program enumeration` 삼분기에 **fixed raw Boolean literals 위 local clause search**라는
실제 계산 조각을 추가한다.

## 결정적 경계

### 1. learned clause는 global law parameter이지 discourse memory cell이 아니다

TM automata state는 corpus 전체에서 공유되는 clause-literal inclusion parameter다. 한 discourse occurrence에서 `entity e`의 `relation r=value`
를 address-separated하게 Write하는 episodic/dynamic state가 아니다.

```text
TM learns:       C_j(x) = conjunction of selected literals
GOAL requires:   Write(a_t,v_t), preserve many bindings, Read(q_t,S_t)
```

clause가 `특정 local bit pattern이면 branch 1`을 학습해도 multiple past entities/values를 분리 저장하거나 current query로 하나를 선택하지 못한다.

### 2. standard input is a fixed binary feature vector

raw GLIM stream을 TM에 넣으려면 window positions, n-grams, bag-of-parts, occurrence relations 또는 time-indexed literals를 먼저 정해야 한다.
fixed window면 long relation을 못 보고, window/lag 수를 늘리면 literals와 automata가 선형 증가한다. bag은 order/binding을 잃고 all-occurrence
relations는 ledger/parser다.

즉 vector embedding은 없지만 **fixed binary feature vector**와 feature-address design은 있다. GLIM bitstream이 그대로 dynamic state algebra가
되는 것은 아니다.

### 3. Relational TM supplies the relation alphabet and grounding substrate

Relational TM은 relations/constants를 propositional inputs로 mapping하고 possible constant-to-variable mappings를 convolution한다. raw text에서
entity spans, predicate identities, arguments, events와 queries를 discover하는 front end가 자동으로 생긴 것이 아니다.

first-order Horn clause가 compact해도 base facts와 relation alphabet은 supplied structure다. raw GLIM-to-DRS compiler의 핵심 병목은 남는다.

### 4. immediate clause feedback is not delayed Write/Read Credit

TM feedback은 input example과 known current target/class에 대해 clause vote를 reinforce한다. observed next GLIM branch를 label로 쓰면 one-step
predictive clauses는 학습할 수 있다.

그러나 clause가 지금 DRT `NEW/BIND/UPDATE` action을 골라 먼 future query loss를 바꾸는 경우, 어느 earlier action/literal inclusion을 수정할지
standard TM update는 정의하지 않는다. eligibility/BPTT/policy gradient/search를 붙이면 GRBE·RAPI·latent program credit 계열이다.

### 5. Compose와 query Read가 없다

two segments의 clause-parameter state는 학습 order에 따라 stochastic updates가 달라지며 independent data summaries로 exact compose되지 않는다.
inference input summaries도 conjunction truth values일 뿐 cross-boundary entity correspondence를 보존하지 않는다.

clause votes는 fixed class/target Read다. arbitrary current query address를 받아 past value 하나를 select하는 inverse Read가 아니다.

### 6. vote is not an exact legal probability

TM clause sum과 threshold/argmax는 classification score다. branch logits/probabilities로 calibrate하고 GLIM-C path에서 mass 1을 보장하려면 별도
probabilistic normalization이 필요하다. 이는 가능하지만 generic output wrapper이며 TM 자체의 guarantee는 아니다.

### 7. hardware positive does not transfer automatically

ASIC/FPGA IoT classification에서의 energy/area positive는 real하지만 current RTX/CPU natural LM, long context와 같은 품질에서의 speed/memory/power
증거가 아니다. clauses/literals가 커지면 automata state와 memory traffic도 증가한다. 현 단계에서 효율 승리를 말하지 않는다.

### 8. GLIM ownership is unproven

TRUE raw proper-part literals가 reusable clauses를 더 짧게 만들 가능성은 있다. 그러나 decoded character identity와 any fixed window can be
provided to matched TOKEN, and SHUFFLE controls can preserve length/frequency. 현재 문헌에는 GLIM TRUE/SHUFFLE/TOKEN interaction evidence가 없다.

known GLIM proper-part natural nonlocal margins are below the required gate. 따라서 clause learning 양성을 GLIM-owned semantic success로 확대하지
않는다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  global finite-state automata for clause-literal inclusion + fixed binary feature extractor
  + optional separate DRT/Event/TMS discourse state.

Write(address,value):
  TM writes global clause structure through automata updates.
  per-context semantic address/value Write is absent unless supplied DRT actions exist.

Compose(S_A,S_B):
  fixed learned clauses evaluate examples in parallel.
  segment discourse states and training summaries do not exact-compose with binding preserved.

Read(query,state):
  fixed output/class clause votes are readable.
  arbitrary semantic query-selective past-value Read is absent.

Credit:
  immediate binary/class target -> clause local stochastic feedback is a real positive.
  delayed DRT Write/Read action credit is absent.

LegalOutput:
  calibrated branch probabilities can be wrapped by GLIM-C; exact mass is supplied by wrapper.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  raw GLIM bit/part literals can be consumed without an embedding lookup.
  fixed positional/window Booleanization can still turn the stream into a generic feature vector.

형식 계약:
  clause formulas are explicit but do not provide segment associative semantic state.
  legal probability needs separate normalization.

공학 경로:
  bitwise conjunction/vote and finite-state updates have real specialized-hardware potential.
  clauses*literals*automata-state bytes and memory traffic must be measured on matched LM quality.

generic 부분:
  Tsetlin automata, propositional/Horn clause learning, binary classification/autoencoding.

GLIM 고유분:
  possible proper-part clause reuse and direct bit input; currently no matched natural evidence.

미확인 주장:
  local clause birth can control long-lived semantic Write/Read and beat controls at natural nonlocal mass.
```

## 최종 판정

`NEW_TSETLIN_LOCAL_BOOLEAN_CLAUSE_BIRTH_BOUND__GIVEN_A_FIXED_FINITE_BINARY_LITERAL_VOCABULARY_AND_AN_IMMEDIATE_SUPERVISED_OR_SELF_SUPERVISED_TARGET_TSETLIN_AUTOMATA_CAN_LEARN_EXPLICIT_CONJUNCTIVE_CLAUSES_BY_DISTRIBUTED_FINITE_STATE_INCLUDE_EXCLUDE_UPDATES_WITHOUT_DENSE_EMBEDDINGS_OR_GLOBAL_ENUMERATION_OF_ALL_CLAUSES__THIS_IS_A_REAL_BIT_NATIVE_LOCAL_PREDICATE_AND_LAW_FIT_POSITIVE_AND_SPECIALIZED_ASIC_FPGA_WORK_SHOWS_A_REAL_HARDWARE PATH_ON_SMALL_CLASSIFICATION_TASKS__THE_TSETLIN_STATE_IS_GLOBAL CLAUSE_STRUCTURE_PARAMETER_NOT_PER_DISCOURSE ADDRESS_VALUE_MEMORY__STANDARD INPUT IS A FIXED BINARY FEATURE VECTOR SO WINDOWS_LAGS_BAGS_OR_RELATIONAL FACTS_MUST_BE_DEFINED AND_LONG_CONTEXT_LITERALS_OR_OCCURRENCES_GROW_THE_STATE_OR_LEDGER__RELATIONAL_TSETLIN_MACHINES_RECEIVE_A_RELATION_CONSTANT_AND_GROUNDING_REPRESENTATION_AND_DO_NOT_BUILD_RAW_ENTITY_PREDICATE_ARGUMENT_OR_QUERY_ADDRESSES_FROM_GLIM_BITS__IMMEDIATE_TARGET_FEEDBACK_DOES_NOT_ASSIGN_DELAYED_CREDIT_TO_EARLIER_DRT_NEW_BIND_UPDATE_ACTIONS_WHOSE_EFFECT_APPEARS_AT_A_FUTURE_QUERY__CLAUSE PARAMETERS_OR_TRUTH VOTES_DO_NOT_PROVIDE_ASSOCIATIVE SEGMENT COMPOSE OR QUERY SELECTIVE PAST VALUE READ__CLASS VOTES_REQUIRE_SEPARATE_CALIBRATION_AND_GLIM_C_NORMALIZATION_FOR_EXACT LEGAL MASS__HARDWARE RESULTS_DO_NOT ESTABLISH SAME DEVICE NATURAL LM QUALITY_SPEED_MEMORY_OR_ENERGY__TOKEN_CAN_USE_MATCHED_BINARY FEATURES AND_GLIM_PROPER_PART_CLAUSE_OWNERSHIP_REMAINS_UNPROVEN__NEW_COMPONENT_POSITIVE_ONLY__NO_DYNAMIC_BINDING_STATE__NO_READY_CANDIDATE`

상태는 `NEW_LOCAL_BOOLEAN_CLAUSE_BIRTH_POSITIVE__NO_DYNAMIC_ADDRESS_VALUE_MEMORY_OR_DELAYED_CREDIT__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 322

Tsetlin clauses를 static predictor가 아니라 Cycle317 DRT actions `NEW/BIND/ASSERT/RETRACT/QUERY`의 controller로 쓰고, Event/TMS state에서
나온 exact future legal-choice counterfactual을 clause automata에 **local delayed reward**로 돌릴 수 있는지 감사한다. standard TM immediate
feedback과 달리 action-conditioned state transition을 포함해야 한다. eligibility trace/REINFORCE, RAPI program search, GRBE credit-only repair,
supplied action labels, combinatorial counterfactual rollouts 또는 noncompositional state면 닫는다.
