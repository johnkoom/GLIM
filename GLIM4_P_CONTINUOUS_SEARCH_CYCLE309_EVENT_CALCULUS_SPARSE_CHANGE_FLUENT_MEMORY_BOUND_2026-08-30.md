# GLIM4-P continuous search — Cycle 309

## 주제

Event Calculus·temporal fluent state가 모든 time point나 mention을 저장하지 않고 relation의 initiation·termination과
inertia만으로 current semantic state를 exact하게 보존·선택 읽는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  ordered tape/span relation은 exact하지만 occurrence와 time에 비례해 커진다.

후보의 직접 메커니즘:
  persistent relation을 fluent로 두고 initiation/termination event만 Write하며
  event가 없을 때 inertia로 current value를 유지한다.

직접 측정값:
  active fluents, change events, rule bits, identity table, interval/history bytes,
  delayed correction replay, query latency, BPC, TRUE/SHUFFLE/TOKEN.

성공 시 달라지는 것:
  repeated mentions와 unchanged time points를 저장하지 않고 `O(time)`을 `O(changes + active facts)`로 바꾼다.

범위 보존:
  supplied symbolic event stream에서의 exact state positive와 raw GLIM event/predicate learning을 분리한다.
```

## 성공 원리에서 유도한 최강 가설

```text
성공 원리 A:
  SDTL처럼 exactness를 유지하되 corpus redundancy가 아니라 state-change redundancy를 제거한다.

성공 원리 B:
  LCC처럼 Write와 Compose가 명시된 associative discrete algebra여야 한다.

사용하는 GLIM 근본 구조:
  legal NextChoice event, canonical codeword boundaries, source-local sequential time.

새 상태 불변량 후보:
  current active fluent map F_t와 sparse initiation/termination deltas Delta_t.

고유 예측:
  natural text의 persistent relations가 GLIM legal event stream에서 sparse delta로 표현되고
  current legal choice가 active fluents를 직접 query한다.

가장 싼 반례:
  event/predicate/identity가 supplied이거나 every mention이 새 fluent/change가 되거나,
  historical/retroactive query 때문에 full log가 필요하면 완성 후보로 승격하지 않는다.
```

## 문헌상 실제 양성

Event Calculus는 event occurrence가 fluent를 initiate/terminate하고, 중간에 terminating event가 없으면 fluent가 inertia로
계속 holds한다고 표현한다. 대표적인 form은 다음과 같다.

```text
Holds(f,t2) <- Happens(e,t1), Initiates(e,f,t1), t1 < t2,
               not Clipped(f,t1,t2)

Clipped(f,t1,t2) <- Happens(e,t), Terminates(e,f,t), t1 <= t < t2
```

- Kowalski·Sergot, *A Logic-Based Calculus of Events*:
  https://doi.org/10.1007/BF03037383
- Artikis·Sergot·Paliouras, *Reactive Reasoning with the Event Calculus*:
  https://arxiv.org/abs/1505.05364
- Tsilionis·Artikis·Paliouras, *Incremental Event Calculus for Run-Time Reasoning*:
  https://doi.org/10.1145/3328905.3329504

RTEC 계열은 time-stamped low-level events와 declarative definitions에서 complex-event intervals를 계산하고, delayed/revised
events에도 affected region만 갱신하는 incremental execution을 연구했다. Event Calculus program 자체를 examples에서 incremental
학습·수정하는 ILP 연구도 존재한다.

- Katzouris et al., *Incremental Learning of Event Definitions with Inductive Logic Programming*:
  https://arxiv.org/abs/1402.5988

따라서 supplied fluent vocabulary, identities, event recognizer와 deterministic effect rules가 있고 query가 current state에 제한되면
다음 positive는 정확하다.

```text
unchanged time points/mentions -> 저장 불필요
initiation/termination          -> sparse delta Write
current HoldsAt(f)              -> active fluent map point Read
```

관계가 긴 구간 유지되고 change가 희소하면 raw time/mention ledger보다 크게 작아질 수 있는 real nonvector memory law다.

## 가장 강한 exact 형태

fluent universe `U`가 정해지고 event effect가 deterministic이면 current state는 bitset/map `F_t subset U`로 쓸 수 있다.

```text
F_{t+1} = (F_t \ K_t) union A_t
```

여기서 `K_t`는 terminate되는 fluents, `A_t`는 initiate되는 fluents다. segment `B`의 effect가 incoming state와 독립인
last-write-wins delta일 때 summary를 다음처럼 쓸 수 있다.

```text
T_B(F) = (F \ K_B) union A_B
```

그리고 두 segment의 transformer composition은 associative다.

```text
T_{A++B} = T_B o T_A
```

같은 fluent에 대한 마지막 effective event만 남길 수 있으므로 current-only query에서는 segment 안의 repeated changes도 줄일 수 있다.
이는 단순한 compressed tape보다 강한 **query-sufficient forgetting law**다.

## 결정적 경계

### 1. positive의 전제에 semantic primitives가 이미 들어 있다

`Happens`, fluent `f`, `Initiates`, `Terminates`, entity/source identity와 event effect rule은 Event Calculus의 입력이다.
raw GLIM bitstream에서 `고용됨`, `퇴사함`, `부정됨`, `현재 주제`, `source가 주장함`을 어떤 fluent/event로 만들지는
formalism이 정하지 않는다.

GLIM-C는 legal character/choice boundary와 sequential time을 제공하지만 predicate/argument/coreference를 제공하지 않는다.
spanner로 low-level events를 뽑으면 Cycle307의 supplied extractor가 돌아오고, rules를 학습하면 ILP/RAPI program search다.

### 2. memory는 time이 아니라 distinct live facts/changes에 비례한다

current-only deterministic state는 elapsed time과 무관할 수 있지만 open-world text에서 new entity, relation value와 source가
계속 생기면 active fluent map 자체가 자란다. every observation이 query-distinct fact거나 fact가 자주 바뀌면

```text
number of changes = Theta(number of observations)
```

이고 change log는 occurrence ledger와 같은 order다. Event Calculus는 sparse persistence를 이용하지 arbitrary information entropy를
없애지 않는다.

### 3. current-only forgetting과 general language memory는 다르다

`F_t`만 남기면 current value는 읽을 수 있지만 다음 query는 답하지 못한다.

```text
언제 시작됐는가?
누가 처음/마지막으로 주장했는가?
그때는 무엇이 참이었는가?
수정 전 source와 수정 후 source가 왜 다른가?
```

history/source/provenance query를 지원하려면 change events와 validity intervals를 남겨야 한다. late/revised event가 과거 state와
후속 derived events를 바꾸면 affected suffix/interval을 replay 또는 dependency/provenance index로 갱신해야 한다.

따라서 exact safe deletion은 query set이 current HoldsAt으로 잠겼을 때만 성립한다. general GLIM-P의 미래 query set을 미리 제한하면
Cycle250 query-set conditional ledger 경계다.

### 4. general rule-dependent segment Compose는 작은 delta가 아니다

`A_B,K_B` summary는 event effects가 incoming state와 독립인 simple last-write-wins일 때 exact하다. event precondition,
derived fluent, negation, concurrency와 recursive rule이 incoming state에 의존하면 segment B는 `F -> F'` transition function이다.

|U| fluents의 arbitrary transformer는 `2^|U|` input states에 대한 결과를 구별할 수 있다. compact rule circuit이 있으면 작을 수 있지만
그 circuit은 supplied domain law다. independent segment summary를 exact 합성하려면 rule circuit, boundary state interfaces,
provenance 또는 replay가 필요하다.

### 5. conflict와 uncertainty는 active bit 하나로 사라지지 않는다

서로 다른 source가 상충하는 fluent를 주장하면 last-write-wins는 의미적으로 정당하지 않다. source별 value, confidence,
alternative world와 temporal overlap을 보존해야 한다. probabilistic Event Calculus는 가능하지만 inference graph/possible-world
state 또는 factorization을 추가한다.

normalized next-choice probability와 contradiction resolution은 inertia만으로 나오지 않는다. uncertainty를 한 scalar confidence로
합치면 source coupling을 잃고, exact posterior를 유지하면 provenance/graph가 자랄 수 있다.

### 6. rule learning은 존재하지만 GLIM 고유 알고리즘은 아니다

ILP는 event definitions을 examples에서 학습할 수 있으나 predicate vocabulary, background knowledge, mode bias와 labels를 사용한다.
search space와 certificates를 모두 세면 RAPI/ILP 계열이고 raw next-bit supervision만으로 arbitrary semantic effects를 식별한다는
보장이 없다.

canonical GLIM encoding은 sequential events의 exact boundary를 줄 수 있지만 TOKEN/character event stream도 동일 Event Calculus를
사용한다. TRUE가 SHUFFLE/TOKEN보다 sparse semantic deltas를 더 잘 만들고 더 짧은 rules를 학습한다는 evidence는 아직 없다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  current active fluent map F_t, supplied event-effect rules, identity table,
  필요시 sparse change/provenance intervals.

Write(address,value):
  recognized event e가 K_t/A_t delta로 fluent를 terminate/initiate한다.
  raw event/predicate/entity birth는 미해결이다.

Compose(S_A,S_B):
  independent last-write-wins deltas는 transformer composition으로 exact associative하다.
  state-dependent rules에는 full boundary transformer/circuit, provenance 또는 replay가 필요하다.

Read(query,state):
  supplied fluent key의 current HoldsAt은 direct point query다.
  historical/source/why query는 retained log/provenance가 필요하다.

Credit:
  event/effect rule이 supplied이면 prediction error를 해당 transition에 줄 수 있다.
  predicate·identity·rule invention과 delayed causal attribution은 ILP/RAPI search에 남는다.

LegalOutput:
  current active fluents가 candidate scores에 evidence를 제공하고 GLIM-C가 legal branch mass를 담당한다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  raw GLIM legal choice sequence는 exact temporal event carrier가 될 수 있다.
  proper-part와 prefix legality는 low-level event boundary를 주지만 semantic fluent를 주지 않는다.

형식 계약:
  current-only deterministic fluent에는 exact query-sufficient forgetting이 존재한다.
  general historical/source query까지 같은 state로 답한다고 확대하지 않는다.

공학 경로:
  active map + sparse delta는 CPU/GPU 모두 단순한 bitset/hash update로 구현 가능하다.
  open-world identity, rule join, delayed correction과 provenance가 실제 병목이다.

generic 부분:
  Event Calculus, temporal database, complex-event recognition, ILP, last-write-wins delta state.

GLIM 고유분:
  canonical bit choice events, legal boundaries와 GLIM-C output execution.

미확인 주장:
  raw GLIM bit training이 event/predicate/identity를 self-ground하고 controls보다 sparse한 semantic delta를 만든다.
```

## 전체 실패사와의 관계

Event Calculus는 exact full history ledger와 다르다. query를 **current state**로 제한하면 unchanged interval을 exact하게 지우는
새로운 conditional invariant가 있다. 따라서 Cycle37/306 compressed tape의 단순 반복은 아니다.

하지만 이 positive는 다음 세 전제에 잠겨 있다.

```text
1. fluent/event/identity vocabulary supplied
2. deterministic or compact supplied effect rules
3. future query limited to current HoldsAt
```

전제를 풀면 occurrence/change ledger, RAPI/ILP search, provenance graph 또는 Cycle250 query-set code로 환원된다.

## 최종 판정

`NEW_EVENT_CALCULUS_SPARSE_CHANGE_MEMORY_BOUND__GIVEN_A_SUPPLIED_FLUENT_EVENT_IDENTITY_VOCABULARY_AND_DETERMINISTIC_EFFECT_RULES_EVENT_CALCULUS_STORES_INITIATION_AND_TERMINATION_CHANGES_AND_USES_INERTIA_TO_PRESERVE_CURRENT_RELATIONS_WITHOUT_REPEATING_UNCHANGED_TIME_POINTS__FOR_CURRENT_ONLY_HOLDSAT_QUERIES_AN_ACTIVE_FLUENT_MAP_AND_LAST_WRITE_WINS_DELTA_TRANSFORMER_CAN_BE_EXACT_QUERY_SUFFICIENT_MEMORY_WITH_SIZE_PROPORTIONAL_TO_ACTIVE_FACTS_OR_CHANGES_RATHER_THAN_ELAPSED_TIME_AND_SEGMENT_TRANSFORMERS_COMPOSE_ASSOCIATIVELY__THIS_IS_A_REAL_NONVECTOR_PERSISTENT_RELATION_MEMORY_AND_SAFE_FORGETTING_POSITIVE_STRONGER_THAN_COMPRESSED_EPISODIC_TAPE__THE_HAPPENS_FLUENT_INITIATES_TERMINATES_ENTITY_SOURCE_AND_EFFECT_RULES_ARE_INPUTS_AND_GLIM_C_SUPPLIES_ONLY_LEGAL_CHARACTER_CHOICE_BOUNDARIES_AND_SEQUENCE_TIME__OPEN_WORLD_DISTINCT_ACTIVE_FACTS_OR_FREQUENT_CHANGES_CAN_STILL_GROW_LINEARLY_WITH_OBSERVATIONS__HISTORICAL_SOURCE_PROVENANCE_WHY_OR_RETROACTIVE_CORRECTION_QUERIES_REQUIRE_CHANGE_INTERVAL_LOGS_DEPENDENCY_INDEXES_OR_REPLAY__STATE_DEPENDENT_PRECONDITIONS_DERIVED_FLUENTS_CONCURRENCY_AND_RECURSION_TURN_A_SEGMENT_SUMMARY_INTO_A_TRANSITION_FUNCTION_OR_RULE_CIRCUIT_OVER_INCOMING_STATE__CONFLICT_AND_UNCERTAINTY_REQUIRE_SOURCE_ALTERNATIVE_WORLD_OR_PROVENANCE_STATE__LEARNING_EVENT_DEFINITIONS_REQUIRES_PREDICATE_VOCABULARY_BACKGROUND_KNOWLEDGE_LABELS_OR_ILP_RAPI_SEARCH_AND_RAW_NEXTBIT_TRAINING_DOES_NOT_IDENTIFY_ARBITRARY_SEMANTIC_EFFECTS__TOKEN_OR_CHARACTER_STREAMS_CAN_USE_THE_SAME_EVENT_CALCULUS_AND_TRUE_GLIM_SPARSE_DELTA_OWNERSHIP_IS_UNPROVEN__PROMISING_MEMORY_COMPONENT_ONLY__NO_COMPLETE_ADDRESS_VALUE_QUERY_BIRTH__NO_READY_CANDIDATE`

상태는 `NEW_EXACT_CURRENT_STATE_FORGETTING_POSITIVE__SPARSE_CHANGE_FLUENT_MEMORY__EVENT_AND_PREDICATE_BIRTH_UNSOLVED__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 310

raw GLIM prediction residual의 discrete change points를 low-level `Happens` 후보로 만들고, 반복 residual-response pairs에서
initiate/terminate effect를 self-supervised하게 식별할 수 있는지 감사한다. Bayesian/vector latent state 없이 bitwise surprise와
legal-choice intervention만 사용한다. 단순 change-point detection/HMM, surface topic shift, no persistent identity, ILP search,
SHUFFLE/TOKEN 동형 또는 event labels 없이는 effect direction을 식별하지 못하면 닫는다.
