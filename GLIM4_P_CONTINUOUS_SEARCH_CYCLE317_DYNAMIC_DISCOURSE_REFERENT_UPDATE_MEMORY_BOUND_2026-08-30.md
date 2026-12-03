# GLIM4-P continuous search — Cycle 317

## 주제

Discourse Representation Theory(DRT)·Dynamic Predicate Logic(DPL)의 context-change semantics가 raw GLIM discourse에서
새 discourse referent를 Write하고 pronoun/query가 accessible address를 Read하며 sequential Compose하는 비벡터 의미 메모리 앞단이 되는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  Cycle309 Event Calculus + Cycle313 TMS는 propositions, referents, events, rules와 queries를 supplied input으로 받는다.

후보의 직접 메커니즘:
  natural-language expression을 input discourse state에서 output discourse state로 가는 update relation으로 해석한다.
  indefinite/name은 fresh referent와 conditions를 쓰고, pronoun은 accessibility domain에서 referent를 읽는다.

직접 측정값:
  referent/condition/accessibility-edge 수, parse/update ambiguity, coreference candidate 수,
  segment composition disagreement, next-choice NLL, TRUE/SHUFFLE/TOKEN.

성공 시 달라지는 것:
  supplied formal semantics 안에서는 address birth, relation Write, sequential Compose와 accessible Read가 한 대수로 닫힌다.

범위 보존:
  formal DRS program execution과 raw text-to-DRS learning을 분리한다.
```

## 성공 원리에서 유도한 최강 가설

```text
검증된 성공 원리 A:
  주소와 내용을 분리하고 current query가 필요한 past relation만 읽어야 한다.

검증된 성공 원리 B:
  Cycle309+313은 sparse current state와 dependency-local correction을 exact하게 유지한다.

사용하는 GLIM 근본 구조:
  ordered legal character/span execution과 exact evidence provenance.

새 상태 불변량 후보:
  DRS = accessible discourse referents + conditions + scoped sub-DRSs,
  문장의 의미 = DRS update relation.

고유 예측:
  raw GLIM morphology가 semantic constructors를 직접 표시한다면 vector 없이 dynamic binding state를 만들 수 있다.

가장 싼 반례:
  constructor lexicon/parser/predicate constants가 supplied이고 pronoun identity가 ambiguity로 남으면 complete 후보가 아니다.
```

## 문헌상 실제 양성

Kamp의 DRT에서 discourse를 처리하면 기존 representation structure `R`가 updated structure `R'`로 바뀐다. indefinite noun phrase는
discourse referent를 도입하고 conditions가 그 referent에 대한 descriptive/predicative information을 기록한다. accessibility constraints는
pronoun이 참조할 수 있는 referents의 범위를 제한한다.

Groenendijk·Stokhof의 DPL은 formula를 assignment에서 assignment로 가는 relation으로 해석해 conjunction/sequencing을 relational
composition으로 다룬다. Muskens는 DRT 핵심을 typed compositional semantics에 embedding할 수 있음을 보였다.

- Hans Kamp, *Discourse Representation Theory: What It Is and Where It Ought to Go*:
  https://doi.org/10.1007/3-540-50011-1_34
- Jeroen Groenendijk & Martin Stokhof, *Dynamic Predicate Logic*:
  https://doi.org/10.1007/BF00628304
- Reinhard Muskens, *Combining Montague Semantics and Discourse Representation*:
  https://doi.org/10.1007/BF00635836

따라서 semantic constructor/lexicon과 parse가 주어진 경우 다음은 real nonvector dynamic-binding positive다.

```text
indefinite/name       -> fresh discourse address Write
predicate/relation    -> condition(addresses) Write
sentence sequencing  -> context-update relation Compose
pronoun/anaphor       -> accessible address candidates Read
scope/negation        -> nested DRS visibility control
```

이는 단순 flat ledger보다 강하다. address, condition과 accessibility가 분리되고 문장 의미가 static label이 아니라 state transformer다.

## 결정적 경계

### 1. DRT는 semantic representation의 실행법이지 raw compiler 학습법이 아니다

raw GLIM spans를 DRS constructors로 바꾸려면 다음이 먼저 필요하다.

```text
word/morpheme segmentation
syntactic scope and argument structure
lexical predicate constant
quantifier/negation/conditional constructor
proper-name/indefinite/pronoun classification
tense/aspect/event mapping
```

고전 DRT construction rules와 compositional variants는 이 translation을 formalize하지만 raw positive text의 next-bit loss만으로 intended
lexicon, parse와 predicate inventory를 유일하게 만든다는 정리는 아니다. supplied parser/lexicon을 넣으면 Cycle313의 missing front end를
외부에서 공급한 것이다.

### 2. fresh referent는 real entity identity가 아니다

indefinite마다 fresh variable `x`를 만드는 것은 occurrence address birth다. 서로 다른 mentions가 same real entity인지, name alias와 description이
같은지, pronoun이 어느 antecedent를 가리키는지는 equality/coreference condition이 더 필요하다.

DRT accessibility는 불가능한 candidates를 제거하지만 가능한 accessible referents가 여러 개면 하나를 선택하지 않는다. salience, agreement,
world knowledge, predicate compatibility 또는 probabilities가 필요하다. Cycle227의 copy/finite-feature/parse trilemma가 다시 나타난다.

### 3. formal relational Compose와 raw segment Compose는 다르다

DRS update relations가 이미 있으면 relational composition은 associative하다.

```text
M(A ++ B) = M(A) ; M(B)
```

그러나 B의 parse, pronoun resolution과 scope는 A가 제공하는 referents/conditions에 의존한다. B alone에서 만든 single compiled DRS를 A와
blindly 합칠 수 없다. exact segment interface는 B를 incoming DRS 위에서 실행하는 transformer/relation 또는 all possible bindings로 유지해야
한다. 이것은 fixed supplied program이면 sound하지만 learned raw summary는 아니다.

### 4. state는 discourse information과 함께 자란다

N개의 independently queryable referents가 각각 independent bit-valued condition을 가지면 `2^N` query-distinct discourse states가 있다.
exact future pronoun/fact query를 허용하려면 `Omega(N)` referent-condition information과 route가 필요하다.

accessibility가 끝난 referent를 지울 수 있지만 natural discourse에서 future remention이 가능한지 raw prefix만으로 sound하게 아는 문제는
Cycle286 ownership/safe-forgetting 경계다. source/history/why query와 correction을 지원하면 DRS/TMS provenance graph가 더 자란다.

### 5. dynamic truth conditions는 prediction·Credit가 아니다

DRT/DPL은 expression이 context를 어떻게 바꾸고 truth conditions를 갖는지 정의한다. 다음 GLIM legal branch의 normalized probability,
constructor learning, ambiguity weights와 predictive Credit는 자동으로 주지 않는다.

probabilistic grammar/semantic parser를 붙이면 parser states/rules/weights를 학습해야 한다. denotation, logical form 또는 supervision이 없으면
latent parses/programs가 observationally equivalent할 수 있고 next-bit likelihood만으로 semantic naming/grounding이 식별되지 않는다.

### 6. GLIM ownership은 아직 local form뿐이다

GLIM-C는 Hangul parts, legal wordform characters와 exact span provenance를 공급할 수 있다. Korean case/ending allomorph가 constructor prior를
줄 수 있지만 full string과 markers는 TOKEN/character stream도 본다. CARO/morphology 계열은 role/content identity와 nonlocal predictive gate를
이미 실패했다.

따라서 DRT memory algebra는 general semantic formalism이고 canonical GLIM-owned law가 아니다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  DRS universe of discourse referents, conditions, scoped sub-DRSs,
  accessibility relation, optional Event Calculus fluents and TMS justifications.

Write(address,value):
  supplied constructor가 fresh dref를 만들고 predicate/event conditions를 분리해 쓴다.
  raw constructor/predicate/coreference birth는 없다.

Compose(S_A,S_B):
  supplied dynamic meanings는 update-relation composition으로 associative하다.
  B의 single raw summary는 incoming A state 없이 pronoun/scope binding을 정할 수 없다.

Read(query,state):
  supplied pronoun/query can restrict/read accessible referents and conditions.
  candidate가 여러 개일 때 selector와 raw query grounding은 별도다.

Credit:
  truth-condition satisfaction 또는 supplied logical supervision은 가능하다.
  raw next-choice loss만으로 constructor, predicate, identity를 birth하지 않는다.

LegalOutput:
  DRS-derived evidence를 GLIM-C legal branch distribution에 별도 probabilistic compiler로 결합해야 한다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM ordered legal spans는 DRS evidence와 constructor provenance carrier가 될 수 있다.
  Hangul assembly alone does not give predicate or referent identity.

형식 계약:
  formal update relation composition, variable alpha-renaming와 scope accessibility를 보존한다.
  raw-string concatenation과 parsed dynamic-meaning composition을 혼동하지 않는다.

공학 경로:
  sparse DRS graph + Event Calculus current map + TMS dependency-local correction은 nonvector implementation 가능하다.
  referent/condition/provenance bytes, candidate resolution work와 irregular graph traversal을 모두 센다.

generic 부분:
  DRT/DPL, dynamic semantics, semantic parsing, coreference, logic evaluation.

GLIM 고유분:
  exact legal evidence spans, local morphological constructors와 output normalization 후보뿐이다.

미확인 주장:
  raw canonical GLIM structure가 controls보다 작은 high-mass DRS compiler와 unambiguous query routing을 학습시킨다.
```

## Cycle309+313과 결합한 정확한 위치

```text
supplied semantic compiler
  -> DRT/DPL: referent birth, scoped condition Write, accessible Read, update Compose
  -> Event Calculus: sparse temporal current fluents
  -> TMS: justification/source dependency and local correction
  -> GLIM-C: exact legal character output
```

이 stack은 vector 없이 dynamic semantic memory를 형식적으로 실행할 수 있다. 그러나 첫 화살표인

```text
raw GLIM bitstream -> semantic constructor/predicate/coreference/query program
```

이 아직 없다. 따라서 완성 알고리즘 후보가 아니라 missing interface를 더 정확히 고정한 supplied-schema architecture다.

## 최종 판정

`NEW_DYNAMIC_DISCOURSE_REFERENT_MEMORY_BOUND__GIVEN_A_SUPPLIED_SEMANTIC_LEXICON_AND_PARSE_DRT_OR_DYNAMIC_PREDICATE_LOGIC_TREATS_EXPRESSIONS_AS_CONTEXT_UPDATE_RELATIONS_INTRODUCES_FRESH_DISCOURSE_REFERENT_ADDRESSES_WRITES_PREDICATE_CONDITIONS_COMPOSES_SENTENCE_MEANINGS_RELATIONALLY_AND_RESTRICTS_PRONOUN_READS_BY_ACCESSIBILITY_WITHOUT_VECTOR_EMBEDDINGS__COMBINED_WITH_CYCLE309_EVENT_CALCULUS_AND_CYCLE313_TMS_THIS_FORMS_A_REAL_NONVECTOR_DYNAMIC_SEMANTIC_MEMORY_STACK_WITH_SCOPED_BINDING_SPARSE_TEMPORAL_STATE_AND_DEPENDENCY_LOCAL_CORRECTION__DRT_CONSTRUCTION_REQUIRES_A_WORD_OR_MORPHEME_LEXICON_SYNTACTIC_SCOPE_ARGUMENT_STRUCTURE_PREDICATE_CONSTANTS_QUANTIFIER_NEGATION_EVENT_CONSTRUCTORS_AND_COREFERENCE_RULES_AND_DOES_NOT_LEARN_THESE_FROM_RAW_NEXTBIT_TEXT__A_FRESH_DISCOURSE_VARIABLE_IS_AN_OCCURRENCE ADDRESS_NOT_REAL_ENTITY_IDENTITY_AND_ACCESSIBILITY_ONLY_FILTERS_CANDIDATES_WHILE_MULTIPLE_ACCESSIBLE_ANTECEDENTS_REQUIRE_SALIENCE_SEMANTICS_WORLD_KNOWLEDGE_OR_PROBABILITIES__FORMAL_UPDATE_RELATIONS_COMPOSE_ASSOCIATIVELY_BUT_A_RAW_SEGMENT_B_CANNOT_BE_COMPILED_INDEPENDENTLY_OF_INCOMING_A_WHEN_PARSE_SCOPE_AND_ANAPHORA_DEPEND_ON_A_UNLESS_B_IS_RETAINED_AS_A_SUPPLIED_STATE_TRANSFORMER_OR_ALL_BINDING_ALTERNATIVES__N_INDEPENDENT_QUERYABLE_REFERENTS_WITH_INDEPENDENT_VALUES_REQUIRE_OMEGA_N_INFORMATION_AND_ROUTE_WHILE_HISTORY_SOURCE_AND_CORRECTION_ADD_PROVENANCE__TRUTH_CONDITIONS_DO_NOT_SUPPLY_NORMALIZED_NEXTCHOICE_PROBABILITIES_PREDICTIVE_CREDIT_OR_RAW CONSTRUCTOR_BIRTH__FULL_GLIM_STRINGS_ARE_TOKEN_SIMULABLE_AND_KNOWN_PROPER_PART_MORPHOLOGICAL_OWNERSHIP_DID_NOT_SOLVE_CONTENT_IDENTITY_OR_NONLOCAL_SELECTION__PROMISING_SUPPLIED_SCHEMA_BINDING_COMPONENT__NO_RAW_GLIM_TO_DRS_COMPILER__NO_READY_CANDIDATE`

상태는 `NEW_FORMAL_DYNAMIC_BINDING_POSITIVE__DRT_EVENT_CALCULUS_TMS_STACK__RAW_GLIM_TO_DRS_COMPILER_UNSOLVED__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 318

raw GLIM-to-DRS compiler를 latent probabilistic type-logical/attribute grammar로 두고 next legal-choice likelihood와 MDL만으로 constructor,
predicate, scope와 coreference program을 marginalize/learn하는지 감사한다. 이는 denotation supervision 없이도 operational DRS update를 birth하는
유일한 직접 연결이지만, PCFG/weighted pushdown/semantic parser, Cycle84 RAPI certificate search, Cycle18 substitution grammar,
GAST/PCBR supplied attribute, latent-label nonidentifiability, chart/proof ledger 또는 TOKEN 동형이면 반복으로 닫는다.
