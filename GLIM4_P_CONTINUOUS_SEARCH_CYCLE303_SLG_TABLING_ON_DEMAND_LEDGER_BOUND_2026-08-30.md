# GLIM4-P continuous search — Cycle 303

## 주제

top-down backward chaining·SLG tabling이 current query에서 raw GLIM occurrence로 직접 내려가 필요한 relation만
즉석 인식하고 answer만 table하여 extensional relation ledger를 피할 수 있는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  Magic Sets는 current query에 관련된 derivation만 계산하지만 grounded EDB facts와 index는 먼저 보존한다.

후보의 직접 메커니즘:
  query에서 top-down으로 rule을 따라가 raw GLIM evidence를 필요할 때만 찾고, 반복 subgoal과 answer만 table한다.

직접 측정값:
  scanned raw bytes, unique subgoals, unique answers, table/proof bytes, repeated work, termination,
  probabilistic explanation bytes, sequential Compose, TRUE 대 SHUFFLE/TOKEN 소유권.

성공 시 달라지는 것:
  full relation EDB를 미리 물질화하지 않고 current query가 실제 요구한 작은 answer subset만 기억한다.

범위 보존:
  Prolog engine 최적화가 아니라 raw GLIM 의미 Write·Read와 장부 감소가 동시에 성립하는지 감사한다.
```

## 성공 원리에서 유도한 최강 가설

```text
성공 원리 A:
  current legal query에서 시작하면 사용하지 않을 relation을 쓰지 않아도 된다.

성공 원리 B:
  같은 recursive subgoal은 answer를 재사용해 proof duplication과 loop를 막는다.

사용하는 GLIM 근본 구조:
  GLIM-C legal NextChoice site를 ground goal로 두고 proper-part matcher를 extensional predicate처럼 호출한다.

새 상태 불변량 후보:
  full corpus relation closure가 아니라 encountered call-answer pairs만 보존한다.

고유 예측:
  natural query stream에서 encountered tables가 full EDB보다 sublinear하면서 같은 next-choice proof mass를 낸다.

가장 싼 반례:
  raw evidence를 매 query마다 scan하거나, query가 누적되며 table이 EDB/proof ledger로 커지거나,
  semantic recognizer/binder를 먼저 공급해야 하면 장부 제거가 아니다.
```

## 문헌상 실제 양성

top-down tabled evaluation은 호출된 subgoal과 계산된 answer를 table에 넣고 같은 호출이 다시 나타나면 program clause를
처음부터 다시 풀지 않고 저장된 answer를 소비한다.

- Tamaki와 Sato의 OLDT는 SLD의 반복·비종료 문제를 tabulation으로 보완했고 finite relation program에 대한 termination과
  completeness를 제시했다: https://doi.org/10.1007/3-540-16492-8_66
- Chen과 Warren의 SLG resolution은 general logic program의 goal-oriented query evaluation에서 positive/negative recursion과
  repeated literal evaluation을 tabling과 delaying으로 처리한다: https://doi.org/10.1145/227595.227597
- Swift와 Warren의 XSB 정리는 bounded term-size를 포함한 큰 program class에서 termination과 좋은 query complexity를 얻고,
  call/answer subsumption과 incremental tabling을 실제 구현한다: https://arxiv.org/abs/1012.5123

따라서 **주어진 logic program과 extensional access path에서 query가 실제 방문한 recursive subgoal만 계산하고 answer를
재사용하는 nonvector demand evaluation**은 진짜 양성이다.

## 결정적 정보 경계

### 1. table은 장부를 없애지 않고 query-driven subset으로 바꾼다

variant tabling의 핵심 상태는 개념적으로 다음과 같다.

```text
T = { normalized_subgoal -> {answers, dependencies, completion state} }
```

같은 subgoal을 다시 계산하지 않는 이유가 바로 이 table에 있다. finite domain에서 종료하는 이유도 distinct subgoal과 answer가
유한하기 때문이다. table을 지우면 repeated resolution과 recursive loop가 돌아오고, 유지하면 call-answer ledger다.

한두 개 selective query에는 `|T| << |full closure|`일 수 있다. 그러나 LM은 거의 모든 위치에서 NextChoice query를 발생시킨다.
시간이 지나며 query binding이 다양한 entity/source constant를 덮으면 table union은 reachable EDB/proof closure까지 자랄 수 있다.
sublinear table은 자연 query distribution이 작은 reusable call set에 집중한다는 별도 law가 필요하다.

### 2. raw GLIM occurrence를 찾는 extensional access가 사라지지 않는다

ground goal `relation(c, X)`에서 raw corpus evidence를 즉석 찾는 경로는 셋뿐이다.

```text
매 query마다 raw GLIM을 훑음       -> corpus scan/replay
constant/predicate별 위치를 색인    -> EDB posting/index ledger
compact recognizer가 관련 위치 생성 -> supplied/learned binder 또는 program
```

GLIM proper-part matcher는 orthographic exact/fragment occurrence에는 쓸 수 있다. 그러나 어떤 mention이 같은 entity인지,
어떤 predicate와 argument role을 갖는지는 만들지 않는다. semantic recognizer를 학습하면 RAPI ILP/program search나 generic
latent predictor이고, 공급하면 외부 parser/schema다.

### 3. answer subsumption은 임의 관계값 보존을 공짜로 주지 않는다

call/answer subsumption은 여러 call이나 answer를 subsumption order·semilattice aggregate로 합칠 수 있다. max/min/count/union처럼
query가 요구하는 sufficient aggregate가 작을 때는 table을 줄이는 실제 공학 양성이다.

하지만 arbitrary historical value를 나중에 다른 query로 읽으려면 distinct answers를 합쳐 버릴 수 없다. 합친 뒤에도 모든
value를 복원할 수 있으면 aggregate가 lossless relation encoding이고 정보량은 원래 answers와 같다. next-choice count만 남기면
frequency model은 되지만 source-addressed relation memory는 아니다.

### 4. probabilistic tabling은 proof ledger를 더 명시적으로 만든다

PITA는 probabilistic logic program을 normal program으로 변환하고 SLG answer subsumption으로 query explanation을 결합한다.
bounded term-size와 finite covering explanations 아래 correctness/termination을 보이고, explanations는 BDD로 보존한다:
https://arxiv.org/abs/1110.0631

이는 weighted RAPI Read를 구현할 수 있다는 양성이다. 동시에 probability를 정확히 계산하려면 overlapping explanations를
BDD/provenance object로 기억해야 함을 보여 준다. proof가 많으면 BDD가 작다는 보장은 없고, clause probabilities·ground random
variables·rules도 이미 공급돼야 한다. Cycle84의 provenance Read/Credit를 없애지 않는다.

### 5. query-time table은 sequential segment Compose가 아니다

segment A를 독립 처리할 때 미래 query와 B가 만든 bindings를 모르면 어떤 subgoal을 table할지 정할 수 없다.

```text
T_q(A ++ B) depends on q, P, and cross-boundary bindings
```

`T(A)`와 `T(B)`의 단순 union은 A의 facts를 B의 query가 새로 요구하는 answers를 포함하지 않는다. 정확성을 회복하려면 raw A를
replay하거나 A의 full EDB/index를 보존하거나 모든 possible call answer를 미리 materialize해야 한다. 셋은 각각 replay,
relation ledger, bottom-up closure다.

incremental tabling도 update dependency graph와 affected table을 유지해 재계산을 줄이는 방법이지 query-independent compact
monoid summary를 주는 방법이 아니다.

### 6. GLIM 소유권은 query legality에만 남는다

GLIM-C는 current site와 legal branch goal을 exact하게 준다. 그러나 table key, unification, SLD/SLG rule evaluation은 generic이다.
full GLIM character code는 TOKEN으로 동일하게 상징화할 수 있다. proper-part predicate가 natural nonlocal relations를 controls보다
짧게 만들고 TRUE-SHUFFLE/TOKEN 각각 `>=0.03 BPC`를 내기 전에는 GLIM-owned semantic state가 아니다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  rule program P + raw corpus or EDB access path + subgoal/answer/dependency table T.
  T는 demand-driven이지만 query/proof ledger다.

Write(address,value):
  tabled subgoal answer를 T에 삽입한다.
  raw GLIM에서 semantic predicate, address와 value를 함께 만드는 연산은 없다.

Compose(S_A,S_B):
  미래 q에 필요한 A answer를 독립 table이 모르므로 raw replay, full EDB/index 또는 all-query materialization이 필요하다.

Read(query,state):
  top-down goal expansion과 table reuse로 current query의 reachable answers만 계산한다.
  이것이 실제 양성이다.

Credit:
  SLG 자체에는 rule learning credit가 없다.
  probabilistic answer에는 clause weights와 explanation provenance/BDD가 필요하다.

LegalOutput:
  GLIM-C가 legal branch와 mass normalization을 담당한다.
  tabling은 output legality를 만들지 않는다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  bit-exact current NextChoice goal과 proper-part literal predicates는 GLIM에서 직접 호출할 수 있다.
  nonlocal semantic predicate와 entity binding은 GLIM legality에서 나오지 않는다.

형식 계약:
  logic program, unification domain, extensional access, selection/delay policy와 bounded-term/finite-answer 조건이 필요하다.
  probability에는 finite covering explanations와 correct subsumption algebra가 추가된다.

공학 경로:
  repeated recursive query와 small reachable subgraph에는 큰 speedup과 termination 개선이 가능하다.
  broad online query stream, weak selectivity, many answers에서는 table·dependency·index bytes가 사실 수에 비례한다.

generic 부분:
  SLD/SLG/OLDT, variant/subsumptive tabling, answer subsumption, BDD provenance, incremental dependency maintenance.

GLIM 고유분:
  legal query seed와 orthographic proper-part recognizer뿐이다.

미확인 주장:
  natural GLIM query stream의 reachable semantic call-answer set이 corpus facts보다 sublinear하며 controls보다 큰 예측질량을 갖는다.
```

## 최종 판정

`NEW_SLG_TABLING_ON_DEMAND_BOUND__GIVEN_A_LOGIC_PROGRAM_AN_EXTENSIONAL_ACCESS_PATH_AND_A_GOAL_SLG_OR_OLDT_EVALUATION_TABLES_NORMALIZED_SUBGOALS_ANSWERS_AND_DEPENDENCIES_SO_RECURSIVE_CALLS_CAN_REUSE_RESULTS_AVOID_MANY_REPEATED_DERIVATIONS_AND_TERMINATE_FOR_LARGE_BOUNDED_FINITE_CLASSES__THIS_IS_A_REAL_NONVECTOR_GOAL_DIRECTED_EVALUATION_POSITIVE__THE_TABLE_IS_ITSELF_A_QUERY_DRIVEN_CALL_ANSWER_LEDGER_AND_REMOVING_IT_RESTORES_DUPLICATE_WORK_OR_NONTERMINATION__ACCESSING_RELATION_C_X_FROM_RAW_GLIM_REQUIRES_A_CORPUS_SCAN_AN_ARGUMENT_POSTING_INDEX_OR_A_SUPPLIED_OR_LEARNED_PREDICATE_RECOGNIZER_AND_BINDER__ANSWER_SUBSUMPTION_COMPRESSES_ONLY_WHEN_A_SMALL_QUERY_SUFFICIENT_AGGREGATE_EXISTS_AND_CANNOT_LOSSLESSLY_PRESERVE_ARBITRARY_SOURCE_ADDRESSED_VALUES_BELOW_THEIR_INFORMATION_CONTENT__ONLINE_NEXTCHOICE_QUERIES_CAN_CAUSE_THE_UNION_OF_TABLES_TO_APPROACH_THE_REACHABLE_EDB_AND_PROOF_CLOSURE__PROBABILISTIC_TABLING_REQUIRES_FINITE_EXPLANATIONS_AND_PROVENANCE_OR_BDD_STATE_AND_DOES_NOT_LEARN_RULES_OR_WEIGHTS__QUERY_DEPENDENT_TABLES_DO_NOT_COMPOSE_FROM_INDEPENDENT_SEGMENT_SUMMARIES_WITHOUT_RAW_REPLAY_FULL_EDB_INDEXES_OR_ALL_QUERY_MATERIALIZATION__GLIM_C_SUPPLIES_ONLY_THE_LEGAL_GOAL_AND_PROPER_PART_MATCHING_SUPPLIES_ONLY_ORTHOGRAPHIC_FACTS__NO_ADDRESS_VALUE_QUERY_BIRTH_NO_NEW_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE`

상태는 `NEW_GOAL_DIRECTED_TABLED_EVALUATION_POSITIVE__QUERY_ANSWER_LEDGER_AND_EXTENSIONAL_ACCESS_TRILEMMA__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 304

constraint logic programming·attributed variables·constraint tabling을 감사한다. distinct ground answer를 전부 저장하지 않고
domain/equality/finite-state constraint 하나로 많은 raw GLIM relation assignments를 intensional하게 보존할 수 있다면 answer-ledger
경계를 줄일 수 있다.

다음이면 즉시 닫는다.

- variable, domain, relation schema와 constraint language를 먼저 공급하면 representation oracle이다.
- arbitrary observed relation마다 constraint가 하나씩 늘면 fact ledger다.
- projection·join·disjunction이 exponential formula/BDD를 만들면 장부를 식으로 옮긴 것뿐이다.
- learned constraint discovery가 ILP/program search이고 natural 적용질량 하한이 없으면 반복이다.
- GLIM proper-part가 아닌 TOKEN도 같은 constraints를 만들면 소유권이 없다.
