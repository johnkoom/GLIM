# GLIM4-P continuous search — Cycle 307

## 주제

document spanner·regex formula·variable-set automaton이 raw GLIM bitstream에서 span tuples를 직접 추출해
position/literal query와 semantic relation query 사이의 binder 간극을 메우는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  compressed ordered tape는 exact evidence를 보존하지만 position/literal pattern밖에 직접 읽지 못한다.

후보의 직접 메커니즘:
  variable open/close operations가 raw GLIM spans를 relation tuple의 arguments로 묶고,
  union·join·projection·selection으로 current query relation을 조립한다.

직접 측정값:
  extractor description/state bits, extracted tuple count/bytes, preprocessing/enumeration latency,
  cross-boundary partial mappings, prediction BPC, TRUE/SHUFFLE/TOKEN, learned rule evidence.

성공 시 달라지는 것:
  별도 dense vector 없이 raw bit positions가 structured relation arguments로 직접 승격된다.

범위 보존:
  supplied extractor execution과 relation/schema learning을 분리해 판정한다.
```

## 성공 원리에서 유도한 최강 가설

```text
성공 원리 A:
  GLIM-C가 제공하는 exact legal character/part boundaries를 extractor의 primitive events로 쓴다.

성공 원리 B:
  relation은 span endpoints를 참조해 raw evidence를 복제하지 않고, fixed automaton은 streaming state로 실행한다.

사용하는 GLIM 근본 구조:
  canonical codeword boundary, 초·중·종 proper-part, legal NextChoice site.

새 상태 불변량 후보:
  raw GLIM document에 대한 finite-state variable-open/close run과 그 span-tuple relation.

고유 예측:
  GLIM legal/part structure가 TOKEN/SHUFFLE보다 작은 extractor로 nonlocal query relations를 생성한다.

가장 싼 반례:
  extractor와 schema가 supplied이고 outputs가 occurrence 수만큼 자라거나,
  meaning/coreference가 surface regular pattern을 넘으면 닫는다.
```

## 문헌상 실제 양성

document spanner `P`는 document string `d`를 spans의 finite relation `P(d)`로 보낸다. regex formula와
variable-set automaton은 변수 `x`의 open/close operations로 substring interval을 capture한다. regular spanners는
union·join·projection 같은 relational algebra로 extractor들을 조립할 수 있다.

- Fagin·Kimelfeld·Reiss·Vansummeren, *Document Spanners: A Formal Approach to Information Extraction*:
  https://doi.org/10.1145/2699442
- Florenzano et al., *Constant delay algorithms for regular document spanners*:
  https://arxiv.org/abs/1803.05277
- Doleschal et al., *Weight Annotation in Information Extraction*:
  https://arxiv.org/abs/1908.11642

sequential variable-set automata는 fixed extractor에 대해 document 길이에 선형인 preprocessing 뒤 document 길이와
독립적인 delay로 mappings를 열거할 수 있다. weighted extension은 semiring transition weights로 confidence/provenance를
annotate하고 ranked enumeration도 정의할 수 있다.

따라서 다음은 real nonvector positive다.

```text
raw string -> span arguments -> relational tuples
fixed extractor -> finite automaton execution
fixed relation algebra -> union/join/projection
fixed weights -> annotated/ranked tuples
```

GLIM-C로 codeword boundaries를 exact 인식하면 extractor는 token embedding 없이 raw GLIM positions와 proper parts를
직접 arguments로 사용할 수 있다.

## 결정적 경계

### 1. extractor는 relation을 실행하지만 의미 predicate를 발명하지 않는다

spanner의 variables, regex/automaton, relation schema와 algebra query는 입력이다. 예를 들어
`source(x), negation(y), before(x,y)` extractor가 있으면 spans를 묶을 수 있지만 raw GLIM next-bit training만으로
`source`, `negation`, scope, coreference가 어떤 predicate인지 만들지는 않는다.

이 규칙을 data에서 학습하면 finite automata/regex/program induction이다. positive examples만으로 intended extractor를
유일하게 식별할 수 없고, negative/counterexample oracle 또는 inductive bias가 필요하다. states/patterns를 계속 추가하면
growing pattern bank·RAPI certificate search로 돌아간다.

### 2. span은 surface address이지 persistent semantic identity가 아니다

span `[i,j)`는 정확한 occurrence address다. 같은 entity의 서로 다른 mentions, pronoun과 antecedent, paraphrase,
implicit argument는 서로 다른 spans다. string-equality selection은 동일 surface substring을 비교할 수 있지만 synonym,
reference, contradiction이나 source trust를 만들지 않는다.

persistent entity ID를 tuple field로 붙이면 ID birth/coreference mechanism이 별도로 필요하다. 모든 occurrence를 identity에
연결하는 mapping을 저장하면 occurrence ledger이고, on-demand로 다시 찾으면 corpus rescan·recognizer가 필요하다.

### 3. compact evaluator와 compact result는 다르다

fixed automaton의 description은 작아도 `P(d)`의 output relation은 작다는 보장이 없다. 길이 n document의 모든 spans는
`Theta(n^2)`개고 k variables의 compatible tuples는 더 커질 수 있다. constant delay는 결과를 빨리 **열거**한다는 뜻이지
전체 result를 constant memory로 lossless 보존한다는 뜻이 아니다.

예측 때 results를 반복 사용하려면 tuple/postings를 materialize하거나 factorized provenance를 저장해야 한다. 저장하지 않으면
매 query마다 preprocessing/scan과 enumeration을 반복한다. 이는 memory를 time으로 옮긴 것이지 state lower bound를 없앤 것이 아니다.

### 4. regular extraction은 general semantic dependency를 덮지 않는다

finite-state extractor는 fixed regular surface relation에는 적합하다. arbitrary nested scope, unbounded copying/equality,
recursive discourse structure는 일반 regular spanner 밖이다. context-free spanners나 recursive Datalog로 넓힐 수 있지만 supplied
grammar/rules, polynomial evaluation, derived-fact/proof state가 추가된다.

string equality를 허용한 core spanner도 equal substrings를 join할 뿐 future behavior가 같은 semantic objects임을 증명하지 않는다.
표현력을 계속 늘리면 Cycle304 TCLP, Cycle302 Datalog, RAPI program/ledger 경계로 돌아간다.

### 5. sequential Compose에는 crossing spans와 identities가 남는다

fixed finite automaton의 accept/reject effect는 segment transition relation으로 Compose할 수 있다. 그러나 span tuple을 나중에
열거하려면 A에서 열린 variable의 start position, B에서 닫힌 endpoint와 alternative runs를 보존해야 한다.

fixed number of variables라도 가능한 open positions/mappings는 document와 함께 늘 수 있다. segment-local tuples만 저장하면
cross-boundary extraction을 놓치고, 모든 boundary partial mappings를 저장하면 occurrence-sized interface가 된다. global entity
identity와 joins까지 있으면 segment-independent compact summary가 아니다.

### 6. weighted spanner는 학습·Credit를 공급하지 않는다

weighted VSet automaton은 **주어진** transitions와 weights의 annotation/provenance propagation을 정의한다. next-character corpus에서
어떤 variable/predicate/state를 만들고 delayed prediction error를 어느 relation에 줄지는 정의하지 않는다.

fixed states의 transition weights만 학습하면 finite-state HMM/CRF/weighted automaton 계열이다. state를 corpus와 함께 늘리면
pattern/history ledger가 되고, full future equivalence로 최소화하면 Cycle114 causal-state quotient다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  supplied VSet automaton/regex formula + current run states/open variables + optional extracted tuple relation.

Write(address,value):
  matched span endpoints와 supplied variable name을 tuple에 쓴다.
  semantic predicate, persistent ID와 intended relation의 raw birth는 없다.

Compose(S_A,S_B):
  acceptor transition effect는 finite relation composition이 가능하다.
  exact span outputs에는 cross-boundary open positions, alternative mappings와 global IDs가 필요하다.

Read(query,state):
  supplied schema/query에 맞는 extracted span tuples를 enumerate/filter/join할 수 있다.
  current semantic query schema와 coreference를 스스로 만들지 않는다.

Credit:
  supplied semiring weights/provenance는 propagate할 수 있다.
  extractor structure learning과 causal predictive credit는 없다.

LegalOutput:
  GLIM-C가 legal codeword/NextChoice를 담당하고 spanner tuple score를 candidate evidence로만 쓴다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM legal codeword/proper-part boundaries를 raw span primitive로 exact 노출할 수 있다.
  이는 orthographic/morphological extraction에는 실제 고유 이점이다.

형식 계약:
  spanner는 string-to-span-relation function이다.
  supplied relation schema execution을 learned dynamic meaning으로 확대하지 않는다.

공학 경로:
  fixed regular extractor는 linear preprocessing과 빠른 output enumeration이 가능하다.
  output/cardinality, boundary mappings, joins와 repeated query scan 비용은 별도로 센다.

generic 부분:
  regex formula, VSet automata, relational algebra, weighted/provenance semirings.

GLIM 고유분:
  canonical bit boundaries, proper-part captures, legal prefix execution.

미확인 주장:
  general semantic relations가 small GLIM-native regular span patterns이고 controls에서는 그렇지 않다.
```

## 전체 실패사 환원

```text
새 핵심 연산:
  surface string spans를 relation tuple arguments로 직접 capture한다.

가장 가까운 과거 계열:
  Cycle293 finite-lookahead relation span, Cycle219 pattern bank, Cycle109 raw rescan/factor graph,
  Cycle108 RAPI extraction, Cycle302/304 rule·constraint query evaluation.

같은 상태 불변량:
  fixed pattern automaton + occurrence-addressed output relation.

새로운 양성:
  position/literal access에서 relational span capture로 contract를 한 단계 올린다.

실패 원인:
  schema/pattern/identity 학습이 외부이고 exact reusable output은 occurrence ledger로 자란다.
```

## 최종 판정

`NEW_DOCUMENT_SPANNER_RELATION_EXTRACTION_BOUND__DOCUMENT_SPANNERS_MAP_RAW_STRINGS_TO_FINITE_RELATIONS_OVER_CAPTURED_SPANS_AND_REGEX_FORMULAS_OR_VARIABLE_SET_AUTOMATA_CAN_OPEN_AND_CLOSE_VARIABLES_WITHOUT_TOKEN_VECTORS__REGULAR_SPANNERS_SUPPORT_RELATIONAL_UNION_JOIN_AND_PROJECTION_AND_FIXED_SEQUENTIAL_EXTRACTORS_CAN_ENUMERATE_MAPPINGS_AFTER_LINEAR_DOCUMENT_PREPROCESSING_WITH_SMALL_DELAY__WEIGHTED_SPANNERS_CAN_PROPAGATE_SUPPLIED_SEMIRING_ANNOTATIONS__THIS_IS_A_REAL_NONVECTOR_SURFACE_RELATION_EXTRACTION_POSITIVE_AND_GLIM_C_CAN_EXPOSE_CANONICAL_CODEWORD_AND_PROPER_PART_BOUNDARIES_AS_EXACT_SPAN_PRIMITIVES__THE_VARIABLES_REGEX_AUTOMATON_RELATION_SCHEMA_AND_QUERY_ARE_SUPPLIED_AND_THE_FORMALISM_DOES_NOT_INVENT_SOURCE_ENTITY_PREDICATE_SCOPE_COREFERENCE_OR_THE_CURRENT_SEMANTIC_QUERY_FROM_NEXTBIT_TRAINING__A_SPAN_IS_AN_OCCURRENCE_ADDRESS_NOT_A_PERSISTENT_SEMANTIC_IDENTITY_AND_STRING_EQUALITY_IS_NOT_REFERENCE_OR_MEANING__A_SMALL_FIXED_EXTRACTOR_CAN_HAVE_THETA_N_SQUARED_SPANS_OR_LARGER_TUPLE_OUTPUT_SO_CONSTANT_DELAY_ENUMERATION_DOES_NOT_IMPLY_COMPACT_REUSABLE_MEMORY__MATERIALIZING_TUPLES_OR_POSTINGS_IS_AN_OCCURRENCE_LEDGER_WHILE_NOT_MATERIALIZING_REQUIRES_RESCAN_AND_REENUMERATION__FINITE_STATE_SEGMENT_EFFECTS_COMPOSE_BUT_EXACT_CROSS_BOUNDARY_SPANS_REQUIRE_OPEN_POSITION_AND_ALTERNATIVE_MAPPING_INTERFACES_THAT_CAN_GROW_WITH_THE_DOCUMENT__MORE_EXPRESSIVE_CONTEXT_FREE_RECURSIVE_OR_EQUALITY_EXTENSIONS_REINTRODUCE_SUPPLIED_GRAMMARS_RULES_JOINS_AND_PROOF_STATE__SUPPLIED_WEIGHTS_PROPAGATE_BUT_EXTRACTOR_STRUCTURE_LEARNING_AND_DELAYED_CAUSAL_CREDIT_REMAIN_AUTOMATA_OR_PROGRAM_INDUCTION__TOKEN_AND_BYTE_STREAMS_CAN_USE_THE_SAME_GENERIC_SPANNER_WHILE_GLIM_OWNERSHIP_IS_LIMITED_TO_ORTHOGRAPHIC_BOUNDARIES__NO_GENERAL_SEMANTIC_ADDRESS_VALUE_QUERY_BIRTH__NO_READY_CANDIDATE`

상태는 `NEW_SURFACE_SPAN_RELATION_POSITIVE__SUPPLIED_EXTRACTOR_AND_OCCURRENCE_OUTPUT_LEDGER__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 308

spanner output을 전부 materialize하지 않고 factorized relation circuit·provenance semiring이 shared span factors와 GLIM
substructure로 exact query answers를 compact하게 보존하는지 감사한다. supplied query factorization, worst-case output/residual
linear growth, cross-boundary identity ledger, generic TOKEN equivalence 또는 Cycle83/109 반복이면 즉시 닫는다.
