# GLIM4-P continuous search — Cycle 318

## 주제

raw GLIM-to-DRS compiler를 latent probabilistic type-logical/attribute grammar로 두고 next legal-choice likelihood와 MDL만으로
constructor, predicate, scope와 coreference update program을 marginalize·학습할 수 있는가.

## 최대강도 후보

```text
State:
  latent typed grammar, DRS update-rule weights, prefix parse forest/chart,
  alternative discourse referent bindings and current DRS states.

Write:
  raw GLIM terminals를 all legal derivations에 추가하고 semantic constructors가 referents/conditions를 쓴다.

Compose:
  supplied type application/attribute unification + semiring forest composition.

Read:
  all parses/DRS states가 예측하는 next legal branch mass를 marginalize한다.

Credit:
  inside/outside next-choice likelihood + grammar/program MDL.

LegalOutput:
  GLIM-C legal branches와 intersect해 exact normalize한다.
```

이 식은 vector 없이도 유한 grammar/program family 안에서 latent syntax와 update-rule weights를 학습할 수 있는 종이 메커니즘이다.

## 선행계보 환원

### Cycle32

Cycle32는 GLIM leaf를 terminal로 둔 probabilistic parse forest, semiring inside composition, Earley next-branch Read,
inside/outside likelihood+MDL과 GLIM-C intersection을 이미 같은 여섯 칸으로 정의했다. 당시 판정은 parse gain이 code-invariant generic
grammar body이고 raw categories를 유도하면 two-sided quotient/latent grammar, head identity를 보존하면 lexical table이라는 것이었다.

### Cycle169

Cycle169은 raw grammar induction을 정확히 분해했다.

```text
LawBirth(D) = AlgebraBirth(D) + LawFit(D | Algebra)
```

raw likelihood로 supplied AB/type grammar 안의 latent categories/rules를 fit하는 양성은 확인했지만 primitive carrier, `/`·`\`, function
application, semantic denotation과 inverse query algebra는 supplied였다. GLIM terminal을 넣어도 supplied algebra + latent labels/weights +
parse chart라는 같은 state다.

### Cycle84·101

Cycle84는 raw grounding encoder, reconstruction decoder, legal NextChoice causal path와 weight를 atomic predicate certificate로 묶고
NLL+MDL Credit까지 정의했다. 미해결은 natural certificate와 feasible search bound였다. Cycle101은 raw-to-symbol source가 neural encoder,
supplied ontology/grammar 또는 DSL program enumeration으로 갈라짐을 확인했다.

DRT constructor를 certificate 또는 grammar production으로 이름만 바꿔도 이 search/grounding blocker는 줄지 않는다.

### GAST/PCBR

GLIM phase/jong을 latent semantic push/pop 또는 address로 둔 natural route는 GAST `0.0270%` mass, `-0.000016 BPC`와 PCBR failure로
봉인됐다. richer operator, stack와 guards는 latent grammar/program induction으로 넘어가며 원래 실패의 수리가 아니다.

## 식별성·공학 반례

1. raw text likelihood가 동일한 latent DRS programs는 predicate label permutation뿐 아니라 unused/redundant referent, scope-compensating
   rules와 observationally equivalent updates를 가질 수 있다. next string distribution만 같으면 truth-conditional identity를 고르지 못한다.
2. exact marginalization은 spans, nonterminals, semantic environments와 referent alignments의 chart/proof forest를 보존한다. DRT state가
   discourse와 함께 자라고 ambiguity까지 곱해진다.
3. grammar family를 작게 고정하면 supplied semantic bias이고, constructors/rules/signatures를 열면 Cycle84 combinatorial program search다.
4. full GLIM terminals은 TOKEN IDs와 bijective라 grammar likelihood를 바꾸지 않는다. proper-part productions는 local morphology prior지만
   known nonlocal content-identity gate를 통과하지 못했다.

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM-C legal terminal/part boundary와 exact output intersection만 직접 사용한다.

형식 계약:
  fixed grammar 안의 forest composition과 mass normalization은 가능하다.
  raw data에서 semantic algebra 자체를 식별하지 않는다.

공학 경로:
  exact chart/DRS alternative 수, rule bank, lexical emissions와 marginalization latency를 총비용으로 센다.

generic 부분:
  PCFG/WPDA/type-logical grammar, attribute unification, semantic parsing, inside/outside.

GLIM 고유분:
  legal terminalization과 local morphology뿐이며 DRS update law ownership은 없다.
```

## 최종 판정

`BLOCKED_REPEAT__LATENT_PROBABILISTIC_DRT_COMPILER_REPEATS_CYCLE32_PARSE_FOREST_CYCLE169_SUPPLIED_TYPED_ALGEBRA_LAW_FIT_AND_CYCLE84_CERTIFIED_PROGRAM_SEARCH__A_FIXED_TYPE_LOGICAL_OR_ATTRIBUTE_GRAMMAR_CAN_MARGINALIZE_LATENT_PARSE_AND_DRS_UPDATE_DERIVATIONS_WITH_SEMIRING_INSIDE_OUTSIDE_NEXTCHOICE_LIKELIHOOD_MDL_AND_GLIM_C_LEGAL_NORMALIZATION_WITHOUT_VECTOR_EMBEDDINGS__BUT_THE_PRIMITIVE_CARRIER_TYPE_COMPOSITION_SEMANTIC_CONSTRUCTORS_PREDICATE_DENOTATIONS_SCOPE_OPERATORS_AND_QUERY_ALGEBRA_ARE_THE_SUPPLIED_HYPOTHESIS_LANGUAGE__OPENING_THESE STRUCTURES_RETURNS_TO_COMBINATORIAL_RAPI_PROGRAM_CERTIFICATE_SEARCH_WITH_NO_NATURAL_ORACLE_OR_FEASIBLE_BOUND__RAW_STRING_LIKELIHOOD_DOES_NOT_IDENTIFY_AMONG_PREDICATE_PERMUTATIONS_REDUNDANT_REFERENTS_SCOPE_COMPENSATING_RULES_OR_OBSERVATIONALLY_EQUIVALENT_DRS_UPDATES__EXACT_MARGINALIZATION_REQUIRES_A_GROWING_PARSE_CHART_PROOF_FOREST_SEMANTIC_ENVIRONMENTS_AND_BINDING_ALTERNATIVES__GAST_AND_PCBR_ALREADY_REFUTED_GLYPH_PHASE_OR_JONG_AS_NATURAL_SEMANTIC_CONTROL_AND_ADDRESS__FULL_GLIM_TERMINALS_ARE_TOKEN_SIMULABLE_WHILE_PROPER_PART_PRODUCTIONS_REMAIN_LOCAL_MORPHOLOGY__NO_NEW_STATE_WRITE_COMPOSE_READ_CREDIT_OR_LEGALOUTPUT_INVARIANT__NO_READY_CANDIDATE`

상태는 `BLOCKED_REPEAT__CYCLE32_84_101_169_GAST_LATENT_GRAMMAR__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 319

Cycle317 DRT의 fresh discourse referent names를 alpha-equivalence 아래 quotient하는 nominal sets/orbit-finite automata가 unbounded name alphabet을
finite rule/state description으로 처리해 address identity overhead를 줄이는지 감사한다. finite registers, live-support width, growing relation
payload, supplied equality/binder, generic data-word automaton, Cycle29/35/40/94/247 반복이면 닫는다.
