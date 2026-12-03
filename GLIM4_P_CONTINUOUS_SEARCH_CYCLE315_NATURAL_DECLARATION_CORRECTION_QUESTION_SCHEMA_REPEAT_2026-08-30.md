# GLIM4-P continuous search — Cycle 315

## 주제

자연 말뭉치의 선언·정정·질문 형식이 proposition/event/query schema를 명시하므로 GLIM-C가 외부 parser 없이 이를 legal execution
trace로 추출해 Cycle309+313 memory kernel의 semantic addresses를 공급할 수 있는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  Event Calculus + TMS는 supplied propositions, events, justifications와 queries가 있어야 한다.

후보의 직접 메커니즘:
  정의/선언 marker에서 proposition Write, 정정 marker에서 source retraction,
  질문 marker에서 query Read를 raw legal spans로 실행한다.

직접 측정값:
  strict match 질량, relation/argument precision, exact inverse replay, state bytes,
  next-choice gain과 TRUE/SHUFFLE/TOKEN.

성공 시 달라지는 것:
  일부 natural text 자체가 별도 label 없이 memory schema를 공급한다.

범위 보존:
  marked construction의 component 성공과 general semantic predictor를 분리한다.
```

## 실제 양성

Cycle104의 권위 결과는 natural explicit definition route에서 이미 다음을 통과했다.

```text
automatic explicit-definition graph discovery
term-sense provenance ledger
query-gated exact bidirectional replay
ordinary path non-degradation
```

따라서 `용어의 뜻은 정의`처럼 address, value와 inverse query를 문장이 직접 명시하면 raw GLIM bit transport와 exact memory execution은
작동한다. 질문 종결형·물음표는 speech-act/query-type prior를, `아니라/정정하면/실은` 같은 marker는 revision candidate를 만들 수 있다.

이는 Cycle309+313 supplied-schema kernel의 schema가 자연 원문에서 전혀 관측 불가능하다는 주장은 틀렸음을 재확인한다.

## 결정적 경계

### 1. 이미 Cycle104의 양성과 동일하다

통과한 strict explicit-definition route는 `479,921,857` characters에서 `1,457` matches였다. match마다 최대 96 frames가 모두 유효하다고
과대계상한 upper mass도

```text
1,457 * 96 / 479,921,857 = 0.0291447%
```

로 general 5% gate의 `1/171.56`이다. 선언·정정·질문으로 이름을 넓혀도 core positive는 동일한 marked address-value-query replay다.

### 2. marker는 relation type이지 arguments와 identity가 아니다

같은 `X는 Y다` 표면은 정의, 분류, 일시 상태, 인용, 가정, 은유가 될 수 있다. `아니다`도 앞 proposition 전체, 한 argument,
presupposition 또는 인용문을 정정할 수 있다. 질문형은 `무엇을 묻는다`는 type은 표시하지만 answer가 들어 있는 persistent relation address를
유일하게 지정하지 않는다.

scope, clause boundaries, entity identity와 source attribution을 정하려면 fixed template/spanner, parser/coreference 또는 occurrence ledger가
필요하다. marker만으로는 같은 표면형의 의미기능을 구별하지 못한다.

### 3. 넓은 discovery는 precision과 교환된다

Cycle104의 broader discourse/definition mining은 label-quality gate를 실패했다. exact pattern을 좁게 두면 high precision·low mass이고,
pattern을 넓히면 ordinary predication/quotation/contrast를 semantic definition 또는 correction으로 오표지한다.

positive next-bit data만으로 intended extractor는 유일하지 않다. 모든 observed matches를 설명하는 여러 incompatible scope/argument extractors가
존재하며 negative/counterexample oracle이나 language bias가 필요하다.

### 4. exact marked relation은 TOKEN-invariant다

full GLIM code는 token ID와 bijective이고 punctuation, literal suffix와 word spans는 TOKEN/character stream에서도 검출된다. Hangul proper-part가
case/ending allomorph를 공유할 수는 있지만 그 local form ownership은 CARO/morphology matched gate에서 이미 작거나 실패했다.

따라서 marked relation replay 성공은 semantic memory의 real positive지만 canonical GLIM-owned general predictor 증거는 아니다.

### 5. TMS 결합은 저장·정정 실행만 개선한다

추출된 proposition을 Cycle313 TMS에 넣으면 source assumption과 justification에 따라 affected consequences를 local retract할 수 있다.
그러나 잘못 추출한 scope/identity를 TMS가 고치지는 않는다. 모든 definitions, revisions와 questions를 보존하면 occurrence/provenance graph가
자라고, current value만 남기면 later source/why/correction query를 잃는다.

### 6. Cycle227·307의 폐쇄를 그대로 만난다

Cycle227은 natural content-identity witnesses가 exact copy, finite feature 또는 parse로 갈라짐을 보였다. Cycle307 document spanner는 raw spans를
relations로 추출하는 real nonvector positive지만 extractor/schema supplied, output occurrence ledger와 semantic identity 부재를 확인했다.

Cycle315에는 이를 깨는 새 State/Write/Compose/Read/Credit 법칙이 없다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  supplied marker/template/spanner + extracted proposition/revision/question occurrence graph
  + Cycle309 current fluent map + Cycle313 justifications.

Write(address,value):
  strict marked construction에서는 exact하다.
  marker-free general proposition/entity address birth는 FAIL.

Compose(S_A,S_B):
  extracted occurrence graph와 TMS edges의 union/repropagation은 가능하다.
  raw-length 독립 fixed semantic summary는 아니다.

Read(query,state):
  strict explicit inverse replay는 통과했다.
  question type만으로 arbitrary answer relation을 고르는 것은 FAIL.

Credit:
  exact replay와 next-choice NLL은 fixed extractor를 평가할 수 있다.
  intended schema/extractor를 positive text만으로 식별하지 못한다.

LegalOutput:
  GLIM-C가 exact legal normalization을 유지한다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM legal spans와 Hangul ending boundaries는 marked constructions의 evidence carrier다.
  semantic argument/scope identity는 canonical bits에 없다.

형식 계약:
  speech-act type, proposition extraction, persistent identity와 query answer selection을 분리한다.

공학 경로:
  strict extractor는 싸고 exact하지만 mass가 0.0291447% 이하의 measured route다.
  broad extractor의 precision, tuple/provenance bytes와 repropagation cost를 모두 센다.

generic 부분:
  template/regex/document spanner, parser, IE, dialogue-act classification, TMS.

GLIM 고유분:
  legal character/part boundary와 local allomorph sharing뿐이며 general relation ownership은 없다.
```

## 최종 판정

`BLOCKED_REPEAT__NATURAL_DECLARATION_CORRECTION_AND_QUESTION_MARKERS_REUSE_CYCLE104_EXPLICIT_DEFINITION_AND_CYCLE307_DOCUMENT_SPANNER_ROUTES__STRICT_MARKED_TEXT_CAN_SUPPLY_ADDRESS_VALUE_OR_QUERY_TYPE_AND_PRIOR_WORK_ALREADY_PASSED_AUTOMATIC_DEFINITION_GRAPH_PROVENANCE_AND_QUERY_GATED_BIDIRECTIONAL_REPLAY__THE_MEASURED_STRICT_ROUTE_HAS_AN_OPTIMISTIC_MASS_UPPER_BOUND_OF_ONLY_0_0291447_PERCENT_WHILE_BROADER_DISCOVERY_FAILED_LABEL_QUALITY__SURFACE_MARKERS_IDENTIFY_A_FINITE_SPEECH_ACT_OR_RELATION_TYPE_BUT_DO_NOT_UNIQUELY_IDENTIFY_PROPOSITION_SCOPE_ENTITY_IDENTITY_SOURCE_EFFECT_OR_THE_ANSWER_RELATION__EXPANDING_THE_ROUTE_REQUIRES_A_SUPPLIED_TEMPLATE_SPANNER_PARSER_COREFERENCE_SYSTEM_OR_OCCURRENCE_LEDGER_AND_POSITIVE_NEXTBIT_TEXT_DOES_NOT_IDENTIFY_THE_INTENDED_EXTRACTOR_AMONG_OBSERVATIONALLY_EQUIVALENT_ALTERNATIVES__EXACT_MARKER_AND_LITERAL_SPAN_REPLAY_IS_TOKEN_INVARIANT_WHILE_GLIM_PROPER_PART_OWNERSHIP_IS_LIMITED_TO_ALREADY_SEALED_LOCAL_ALLOMORPH_EFFECTS__ADDING_CYCLE309_EVENT_CALCULUS_AND_CYCLE313_TMS_IMPROVES_EXECUTION_AND_DEPENDENCY_LOCAL_RETRACTION_AFTER_EXTRACTION_BUT_DOES_NOT_REPAIR_WRONG_OR_MISSING_SEMANTIC_ADDRESSES__CYCLE227_ALREADY_SPLIT_NATURAL_IDENTITY_WITNESSES_INTO_COPY_FEATURE_OR_PARSE_AND_CYCLE307_SEALED_SUPPLIED_SCHEMA_AND_OCCURRENCE_OUTPUT_GROWTH__NO_NEW_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE`

상태는 `BLOCKED_REPEAT__CYCLE104_227_307_MARKED_SCHEMA_ROUTE__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 316

표면 marker가 schema를 공급하지 않아도, 두 raw GLIM spans가 넓은 left/right contexts에서 서로 치환될 때 future legal-choice distribution을
보존한다면 같은 proposition/entity address로 합치는 **predictive syntactic congruence**를 만들 수 있는지 감사한다. 이는 vector similarity가
아니라 discrete substitution equivalence와 quotient composition을 쓴다. Myhill-Nerode/causal-state quotient, context table, literal morphology,
unbounded context tests, distributional synonymy failure, TOKEN 동형 또는 Cycle114/225 반복이면 닫는다.
