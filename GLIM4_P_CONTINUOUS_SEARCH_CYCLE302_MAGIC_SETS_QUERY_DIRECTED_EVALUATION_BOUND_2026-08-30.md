# GLIM4-P continuous search — Cycle 302

## 주제

query-directed partial evaluation·Magic Sets가 current GLIM query를 symbolic rule program에 역전파해,
큰 관계 장부를 허용하더라도 필요한 관계만 선택 읽는 완성 경로가 되는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  raw GLIM next-loss에서 address, value, query가 함께 태어나고 이후 current query로 필요한 값만 읽혀야 한다.

후보의 직접 메커니즘:
  bound query argument를 rule body 전체에 sideways propagation하여 관련 extensional fact와 proof만 bottom-up 계산한다.

직접 측정값:
  query-equivalent answer, touched EDB tuples, derived tuples, magic tuples, index bytes, peak RAM,
  sequential Compose, weighted proof mass, TRUE 대 SHUFFLE/TOKEN 소유권.

성공 시 달라지는 것:
  full relation closure를 매번 물질화하지 않고 current GLIM legal choice에 필요한 proof만 계산한다.

범위 보존:
  database query 최적화 자체가 아니라 raw GLIM 의미기관의 Write·Read 완성 여부를 감사한다.
```

## 성공 원리에서 유도한 최강 가설

```text
성공 원리 A:
  RAPI의 proof-derived Read는 current legal query에 도달하는 proof만 필요하다.

성공 원리 B:
  GLIM-C가 current legal site와 branch를 exact query seed로 줄 수 있다.

사용하는 GLIM 근본 구조:
  current GLIM choice를 magic seed로 쓰고 certificate Horn rules 안으로 binding을 전파한다.

새 상태 불변량 후보:
  query와 무관한 full closure 대신 query-bound demand closure M(q)를 유지한다.

고유 예측:
  M(q)가 원래 RAPI program과 같은 NextChoice answer/proof mass를 더 적은 touched fact로 낸다.

가장 싼 반례:
  grounded EDB facts, predicate/argument schema, rule bank와 query binding을 먼저 공급해야 한다면
  새 의미상태가 아니라 기존 관계 장부의 실행 최적화다.
```

## 문헌상 실제 양성

Magic Sets는 query의 bound argument를 adornment와 magic predicate로 rule body에 전파한다. 그 결과 원래
top-down query가 요구할 facts만 bottom-up fixpoint에서 생성하도록 program을 rewrite할 수 있다.

- Bancilhon et al.의 원형은 logical rule의 bottom-up/forward-chaining evaluation을 query-directed하게 rewrite한다:
  https://doi.org/10.1145/6012.15399
- Beeri와 Ramakrishnan은 sideways information passing strategy를 형식화하고 recursive Horn query evaluation에서
  Magic Sets의 적용 범위와 correctness를 분석했다:
  https://cris.huji.ac.il/en/publications/on-the-power-of-magic-2/
- Faber, Greco, Leone는 negation을 가진 Datalog까지 generalized Magic Sets를 확장해 query-equivalent한 작은 grounding을
  목표로 했다: https://doi.org/10.1016/j.jcss.2006.10.012

따라서 **주어진 rule program·ground facts·bound query에서 irrelevant derivation을 억제하는 nonvector 선택 계산**은
진짜 양성이다. 예를 들어 `NextChoice(site, branch)`의 `site`가 bound라면 그 binding을 proof rules의 source·relation
arguments로 역전파해 관련 proof만 만들 수 있다.

## 결정적 정보 경계

### 1. Magic Sets는 demand를 전파하지 predicate와 fact를 발명하지 않는다

rewrite 입력은 이미 다음을 포함한다.

```text
P      = predicate names, argument roles, Horn/Datalog rules
F      = grounded extensional relation facts
q(c,?) = predicate와 bound constant c를 가진 query
SIPS   = 어느 body argument로 binding을 전달할지 정하는 strategy
```

Magic predicate `magic_p(c)`는 `c`를 새로 발견하지 않는다. 이미 query나 앞선 grounded atom에 있는 constant를 전달한다.
raw GLIM에서 `c`가 full 문자열이면 token-ID와 같은 exact content key이고, proper-part이면 local orthographic key다.
entity·event·source·relation constant와 predicate를 만들려면 여전히 RAPI certificate grounding, supplied parser/schema,
또는 occurrence ledger가 필요하다.

### 2. 계산량을 줄여도 EDB 장부는 사라지지 않는다

Magic Sets는 query와 무관한 derived tuples를 덜 만들 수 있지만 extensional fact `F` 자체를 압축하는 정리가 아니다.
bound argument로 필요한 tuple만 찾으려면 predicate/argument index 또는 posting이 필요하다. index가 없으면 `F` scan이고,
index가 있으면 관계 장부와 함께 저장비가 든다.

또한 magic predicate와 adorned rule이 추가된다. Sippu와 Soisalon-Soininen의 분석은 magic facts 때문에 원래
bottom-up evaluation보다 생성 fact가 한 자릿수 배가 아니라 order-of-magnitude로 많아질 수도 있음을 지적하고,
factorized magic에서야 seminaive evaluation 대비 선형 bound를 제시한다:
https://researchportal.helsinki.fi/en/publications/an-analysis-of-magic-sets-and-related-optimization-strategies-for/

따라서 selective query에서는 큰 공학 이득이 가능하지만 무조건 더 작거나 빠르다는 판정은 틀리다.

### 3. rule·weight learning과 causal credit는 외부다

Magic rewrite는 `P`의 clause를 고르거나 확률 weight를 학습하지 않는다. RAPI의 certificate search, NLL/MDL credit,
승격·삭제는 그대로 필요하다. Boolean query-answer equivalence도 여러 proof가 같은 answer에 기여하는 확률질량,
recursive proof cycle, duplicate derivation과 branch normalization의 보존을 자동 보장하지 않는다.

provenance/semiring-aware rewrite를 별도로 증명하면 Cycle84 RAPI의 weighted Read 실행기가 될 수 있지만, 그것도
이미 존재하는 proof semantics를 보존하는 compiler다. 새 address/value learning law가 아니다.

### 4. query-specific demand closure는 sequential State Compose가 아니다

Magic program과 closure는 `q`의 binding pattern에 의존한다. segment A와 B를 독립 요약할 때 미래 query를 모르면
어떤 magic facts가 필요할지 정할 수 없다.

```text
M_q(A ++ B) != Compose(M_?(A), M_?(B))
```

일반적으로 full `F_A`, `F_B`, fixed program `P`를 보존한 뒤 query 시 union closure를 계산해야 한다. cross-boundary
relation에는 global occurrence ID나 join key도 필요하다. 모든 possible query의 magic closure를 미리 유지하면 full closure나
query별 materialized view 장부로 수렴한다.

### 5. GLIM-C query seed는 합법 위치이지 semantic binding이 아니다

GLIM-C는 현재 bit choice site와 legal branches를 exact하게 준다. 이것은 `NextChoice(current_site, branch)` seed에는 충분하다.
그러나 과거의 어떤 source/entity/relation이 current site와 관련되는지는 주지 않는다. 그 binding을 외부 parser나 exact
content key로 넣으면 목표의 빠진 의미 주소를 공급한 것이다.

full canonical GLIM bit encoding은 relation arguments를 바꾸지 않는 bijection이므로 TOKEN도 같은 Magic Sets rewrite를
실행할 수 있다. proper-part certificate가 자연 데이터에서 TRUE-SHUFFLE/TOKEN 각각 `>=0.03 BPC`를 만들기 전에는
GLIM 소유권도 없다.

## AIA-RAPI 후속 기록과의 정확한 관계

Cycle84의 paper RAPI는 closed certificate bank가 존재할 때 weighted NextChoice Read와 causal Credit을 형식상 완성했다.
Cycle107은 이를 AIA certificate로 좁혀 `READY_FOR_APPROVAL`이 됐다. 그러나 승인 후 실제 1M은 full RAPI가 아니었다.

```text
실제 State = sentence 안에서 관측된 pair_id 집합
실제 Read  = 활성 pair_id별 future choice count 평균
빠진 것    = occurrence address, content value, query-selective proof, segment Compose
```

Cycle108은 이를 `INVALID_AS_FULL_RAPI__VALID_Z_ONLY_ABLATION_SEALED`로 판정했다. Magic Sets는 full RAPI가 구현됐을 때
그 proof evaluation을 줄일 수는 있지만, 빠졌던 `(address,value,query)` 동시 탄생이나 natural grounding을 채우지 않는다.
따라서 sealed AIA 설정의 threshold·seed·폭 변경 재실험 근거도 아니다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  fixed rule program P + grounded EDB facts F + argument index I + query-specific magic closure M_q.
  M_q는 선택 계산 상태지만 P/F/I를 대체하지 않는다.

Write(address,value):
  grounded tuple을 predicate와 arguments 아래 F/I에 삽입한다.
  raw GLIM bits에서 predicate, address, value를 만드는 연산은 없다.

Compose(S_A,S_B):
  fixed P 아래 F_A union F_B의 closure는 계산 가능하다.
  query-independent compact segment summary는 아니며 cross-boundary ID/join reconciliation이 필요하다.

Read(query,state):
  bound query를 magic seed로 넣어 관련 rule/fact derivation만 수행한다.
  이것이 후보의 유일하고 실제인 양성이다.

Credit:
  rewrite 자체에는 학습·weight credit가 없다.
  RAPI certificate NLL/MDL와 provenance weight semantics가 별도로 필요하다.

LegalOutput:
  GLIM-C가 legal branches와 mass normalization을 담당한다.
  Magic Sets는 legality를 만들지 않는다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM-C current legal site를 exact bound query로 사용할 수 있다.
  GLIM bit의 proper-part 구조가 semantic relation constant를 자동 생성하지는 않는다.

형식 계약:
  fixed Datalog/Horn program, grounded EDB, SIPS, bound query와 query-answer equivalence proof가 필요하다.
  weighted next-choice에는 provenance와 duplicate/cycle-safe mass semantics가 추가로 필요하다.

공학 경로:
  selective query와 좋은 index에서는 touched tuples와 intermediate closure를 크게 줄일 수 있다.
  poor binding/selectivity에서는 full scan에 가깝고 magic facts·adorned rules가 오히려 늘 수 있다.

generic 부분:
  Magic Sets, adornment, SIPS, seminaive fixpoint, database indexes.

GLIM 고유분:
  current query seed의 bit-exact legality뿐이다. relation grounding과 rule learning은 아직 generic/missing이다.

미확인 주장:
  natural GLIM proper-part에서 reusable grounded relation facts와 rules가 controls보다 짧게 태어나고,
  Magic-bound Read가 의미 있는 nonlocal BPC 질량을 갖는다.
```

## 최종 판정

`NEW_MAGIC_SETS_QUERY_DIRECTED_EVALUATION_BOUND__GIVEN_A_DATALOG_OR_HORN_PROGRAM_GROUNDED_EXTENSIONAL_RELATION_FACTS_A_SIDEWAYS_INFORMATION_PASSING_STRATEGY_AND_A_PARTIALLY_BOUND_QUERY_MAGIC_SETS_PROPAGATES_QUERY_BINDINGS_THROUGH_ADORNED_RULES_AND_CAN_SUPPRESS_MANY_IRRELEVANT_BOTTOM_UP_DERIVATIONS_WHILE_PRESERVING_QUERY_ANSWERS__THIS_IS_A_REAL_NONVECTOR_QUERY_SELECTIVE_EXECUTION_POSITIVE_AND_CAN_CONDITIONALLY_COMPILE_A_FULL_RAPI_NEXTCHOICE_PROOF_READ__IT_DOES_NOT_CREATE_PREDICATES_ARGUMENT_IDENTITIES_GROUNDED_FACTS_CAUSAL_RULES_OR_THE_SEMANTIC_QUERY_BINDING__THE_EXTENSIONAL_OCCURRENCE_LEDGER_AND_ARGUMENT_INDEX_REMAIN_WHILE_MAGIC_FACTS_AND_ADORNED_RULES_CAN_INCREASE_INTERMEDIATE_MATERIALIZATION__RULE_AND_WEIGHT_LEARNING_REMAIN_RAPI_CERTIFICATE_SEARCH_AND_BOOLEAN_QUERY_EQUIVALENCE_DOES_NOT_AUTOMATICALLY_PRESERVE_PROBABILISTIC_PROOF_MASS_DUPLICATES_OR_CYCLES__QUERY_SPECIFIC_MAGIC_CLOSURE_IS_NOT_QUERY_INDEPENDENT_SEQUENTIAL_SEGMENT_COMPOSE_AND_CROSS_BOUNDARY_RELATIONS_REQUIRE_FULL_FACTS_GLOBAL_IDS_OR_REPLAY__GLIM_C_SUPPLIES_ONLY_THE_LEGAL_NEXTCHOICE_SITE_WHILE_NONLOCAL_RELATION_GROUNDING_AND_TRUE_OWNERSHIP_REMAIN_UNPROVEN__CYCLE108_SEALED_ONLY_THE_Z_ONLY_AIA_ABLATION_AND_MAGIC_SETS_DOES_NOT_SUPPLY_ITS_MISSING_ADDRESS_VALUE_QUERY_CONTRACT__NO_NEW_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE`

상태는 `NEW_QUERY_DIRECTED_RULE_EVALUATION_POSITIVE__RAPI_READ_COMPILER_ONLY__GROUNDING_LEARNING_AND_LEDGER_UNCHANGED__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 303

top-down backward chaining·SLG tabling을 감사한다. Magic Sets가 full EDB를 보존하는 문제를 못 없앴다면, current query에서
raw GLIM occurrence로 거꾸로 내려가 필요한 relation만 즉석 인식하고 answer만 table하는 경로가 extensional ledger를 피할 수 있는지
확인한다.

다음이면 즉시 닫는다.

- raw occurrence를 매 query마다 재탐색하면 corpus scan/replay다.
- tabled subgoal·answer가 query 수와 함께 자라면 query/proof ledger다.
- predicate recognizer와 argument binder를 공급하면 외부 schema/parser다.
- memoization을 없애면 recursive duplicate work 또는 nontermination이고, 유지하면 장부다.
- probabilistic answers가 full RAPI provenance와 rule learning을 다시 요구하면 실행기 변형뿐이다.
