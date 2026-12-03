# GLIM4-P continuous search — Cycle 305

## 주제

Presburger arithmetic·semilinear sets가 raw GLIM bitstream의 count·offset·congruence relation을 작은 discrete state로
보존하고 concatenation 아래 Compose하면서 동적 의미·문맥 관계까지 선택 읽을 수 있는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  TCLP compaction은 low-description constraint family를 공급해야 하고 arbitrary relation realization은 남는다.

후보의 직접 메커니즘:
  GLIM event count·position offset·modular relation을 finite union of linear sets로 저장하고 addition/projection으로 합성한다.

직접 측정값:
  semilinear components/generators/formula bits, integer precision, exact order distinction, point Read,
  Compose formula size, solve latency, TRUE 대 SHUFFLE/TOKEN.

성공 시 달라지는 것:
  corpus 길이와 무관한 finite arithmetic law와 logarithmic-size counters로 long context를 exact하게 요약한다.

범위 보존:
  arithmetic solver 자체가 아니라 ordered semantic relation state가 되는지 직접 감사한다.
```

## 성공 원리에서 유도한 최강 가설

```text
성공 원리 A:
  LCC처럼 exact result-preserving algebra만 압축에 쓴다.

성공 원리 B:
  long context를 여러 시간척도에서 잃지 않되 physical state bits를 모두 센다.

사용하는 GLIM 근본 구조:
  legal choice event와 초·중·종 bit occurrence를 integer counters와 offsets로 직접 쓴다.

새 상태 불변량:
  relation-support set R subset N^d의 finite semilinear presentation.

고유 예측:
  natural GLIM context relations가 TOKEN/SHUFFLE보다 적은 linear components로 닫히고 query projection도 exact하다.

가장 싼 반례:
  additive state가 AB/BA를 합쳐 다른 next law를 구별하지 못하거나 components가 observations와 함께 늘면 닫는다.
```

## 문헌상 실제 양성

linear set은 base vector `b`와 period vectors `p_i`로 다음을 표현한다.

```text
L(b; p_1,...,p_m) = { b + n_1 p_1 + ... + n_m p_m : n_i in N }
```

semilinear set은 finite union of linear sets다. Ginsburg와 Spanier는 semilinear subsets of `N^d`와 modified Presburger-definable
sets의 동치를 보였다: https://msp.org/pjm/1966/16-2/pjm-v16-n2-p09-p.pdf

Parikh map `Psi(w)`는 각 alphabet symbol의 occurrence count vector다. concatenation에 대해

```text
Psi(u ++ v) = Psi(u) + Psi(v)
```

이고 context-free language의 Parikh image가 semilinear라는 Parikh theorem이 성립한다:
https://doi.org/10.1145/321356.321364

따라서 반복 count, affine offset, modular class, finite union of arithmetic progressions처럼 실제 relation이 semilinear할 때
bounded number의 bases/periods와 logarithmic-precision integers로 무한하거나 큰 ground set을 intensional하게 표현하고 projection할 수
있다. 이것은 nonvector exact symbolic compression과 associative Compose의 진짜 양성이다.

## 결정적 정보 경계

### 1. 가장 강한 자연 Compose가 순서를 정확히 버린다

Parikh addition은 commutative다.

```text
Psi(A ++ B) = Psi(A) + Psi(B) = Psi(B) + Psi(A) = Psi(B ++ A)
```

그러나 language에는 `P(next|AB) != P(next|BA)`인 경우가 일반적이다. 예를 들어 source mention 뒤에 negation이 온 history와
negation 뒤 source mention이 온 history는 같은 event counts를 가질 수 있지만 query answer가 다르다.

Parikh theorem의 힘은 context-free 순서를 semilinear state가 보존한다는 뜻이 아니다. **symbol order를 잊은 image**만 regular/semilinear로
표현된다는 뜻이다. 따라서 pure semilinear count state는 ordered semantic memory가 아니라 bag/count statistic이다.

### 2. 순서를 arithmetic coordinates로 되살리면 상태가 자란다

각 occurrence position `i`, source ID, relation endpoint를 integer variable로 넣으면 order comparisons와 offsets를 Presburger formula로
표현할 수 있다. 그러나 later query가 arbitrary occurrence를 구별하려면 그 variables나 query-answer function을 남겨야 한다.

```text
bounded number of position summaries -> 서로 다른 ordered histories 충돌
one variable/constraint per occurrence -> occurrence ledger
fixed M-gram/count coordinates         -> finite-order Markov/CTW/LCC
learned arithmetic roles               -> RAPI/ILP/program search
```

이는 Cycle289의 fixed-dimensional additive sufficient statistic 경계와 Cycle250의 query-function code 하한이다.

### 3. finite union의 component 수는 bounded가 아니다

모든 finite subset of `N^d`는 singleton linear sets의 finite union이므로 semilinear하다. 즉 expressibility 자체는 압축을 뜻하지 않는다.
arithmetic progression을 공유하지 않는 N개의 isolated facts는 N개의 bases/disjuncts를 요구할 수 있다.

`finite union`에서 finite는 corpus와 무관한 constant라는 뜻이 아니다. online observations마다 component가 늘면 semilinear presentation이
exact relation ledger의 다른 문법일 뿐이다. Cycle282의 realization entropy lower bound도 그대로다.

### 4. arithmetic coordinate는 semantic address를 발명하지 않는다

GLIM character code와 proper parts를 integer로 읽을 수는 있다. 그러나 full character code는 token ID와 bijective하고, code integer의
addition/order/mod relation은 orthography convention에 의존한다. entity sameness, subject-of, cause-of, scope가 그 arithmetic에 invariant라는
증거는 없다.

semantic constants를 별도 integers로 enumerate하면 arithmetic relation은 supplied ID database다. arbitrary renaming에서 meaning이
보존돼야 하는데 numeric `<`, `+`, `mod`는 renaming-invariant가 아니다. equality만 남기면 nominal/register ledger 경계로 돌아간다.

### 5. Presburger closure는 작은 formula와 싼 execution을 보장하지 않는다

Presburger arithmetic은 addition/order/quantification으로 semilinear sets를 정의하고 projection에 닫혀 있다. 하지만 quantifier elimination과
decision complexity는 일반식에서 매우 크다. Fischer와 Rabin은 full Presburger decision에 nondeterministic doubly-exponential lower bound를
제시했다: https://dspace.mit.edu/handle/1721.1/148872

Oppen은 deterministic triply-exponential upper bound를 제시했다:
https://doi.org/10.1016/0022-0000(78)90021-1

실제 제한된 quantifier-free difference/mod constraints는 훨씬 쌀 수 있지만, 그 제한이 natural semantic relation에 맞는다는 별도 증거가
필요하다. representation closure를 constant-time/compact Compose로 확대하면 틀리다.

### 6. probability와 Credit는 여전히 없다

semilinear set은 possible integer tuples의 support다. 각 tuple이나 region의 empirical next-choice probability는 주지 않는다. 하나의 linear
component 안의 tuples가 같은 future law라는 증거가 없으면 weights/counts를 분리해야 한다.

region별 weights가 observations와 함께 늘면 weighted constraint/PSDD ledger이고, fixed parametric weights면 small exponential-family
가정이다. 어느 future error가 bases/periods/components를 생성·수정하는지도 program structure learning이다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  finite union of linear sets U_j L(b_j;P_j), integer counters, boundary/interface identities.
  component 수와 integer precision을 physical bits로 모두 센다.

Write(address,value):
  supplied arithmetic coordinates를 existing component에 포함하거나 새 base/period를 추가한다.
  semantic address/value coordinate의 raw birth는 없다.

Compose(S_A,S_B):
  Parikh/count state는 Minkowski addition으로 exact associative Compose가 된다.
  대신 order를 잃는다. ordered point relations에는 occurrence interfaces와 formula growth가 필요하다.

Read(query,state):
  supplied arithmetic tuple의 membership, projection, congruence query는 가능하다.
  arbitrary source-addressed past value와 natural semantic query constructor는 없다.

Credit:
  fixed formula의 count update는 exact하다.
  base/period/component discovery와 probabilistic weights의 delayed credit는 정의되지 않는다.

LegalOutput:
  GLIM-C가 legal branch와 mass 1을 담당한다.
  semilinear support는 joint next-choice distribution이 아니다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM legal choice/part occurrences를 counters로 직접 유지할 수 있다.
  이 구조는 orthographic frequency와 length/offset에 강하고 semantic binding을 주지 않는다.

형식 계약:
  Parikh Compose는 exact하지만 commutative하다. order를 보존하는 확장은 interface identities와 formula size를 포함해야 한다.

공학 경로:
  small semilinear relation에는 compact storage와 fast restricted arithmetic query가 가능하다.
  unrestricted projection/QE와 component explosion은 branchy serial 비용이며 dense GPU 우위 근거가 없다.

generic 부분:
  Presburger arithmetic, semilinear set, Parikh image, counter automata, integer constraint solving.

GLIM 고유분:
  legal/part event definitions뿐이다. full counts와 arithmetic constraints는 TOKEN/SHUFFLE도 동일하게 가질 수 있다.

미확인 주장:
  natural nonlocal query-answer relation이 canonical GLIM에서 bounded-component semilinear family이고 controls에서는 그렇지 않다.
```

## 전체 실패사 환원

```text
새 핵심 연산:
  semilinear presentation과 additive/Minkowski Compose.

가장 가까운 과거 계열:
  Cycle289 fixed-dimensional additive sufficient statistic, Cycle282 constraint realization entropy,
  Cycle250 query-function code, Cycle241 flow/count learner.

같은 상태 불변량:
  fixed arithmetic/count feature totals + boundary residual.

실패 원인:
  commutative state가 order와 occurrence binding을 잃고, 이를 복원하는 coordinates/components가 corpus와 함께 자란다.

비동형 차이:
  semilinear sets는 finite unions, periods, modular relations와 exact projection을 허용한다.

코드 전 반례:
  `AB`와 `BA`가 같은 Parikh vector지만 서로 다른 required next answer를 갖는다.
  singleton arithmetic facts N개에는 shared period가 없어 N개 components가 남는다.
```

추가 표현력은 count/offset families를 넓히지만 missing address/query birth와 order lower bound를 바꾸지 않는다.

## 최종 판정

`NEW_PRESBURGER_SEMILINEAR_BOUND__SEMILINEAR_SETS_ARE_FINITE_UNIONS_OF_LINEAR_BASE_PLUS_PERIOD_SETS_AND_COINCIDE_WITH_PRESBURGER_DEFINABLE_SUBSETS_OF_NATURAL_NUMBER_VECTORS__PARIKH_IMAGES_COMPOSE_BY_VECTOR_ADDITION_AND_CONTEXT_FREE_LANGUAGE_PARIKH_IMAGES_ARE_SEMILINEAR__THIS_IS_A_REAL_EXACT_NONVECTOR_COMPRESSION_AND_ASSOCIATIVE_COMPOSE_POSITIVE_FOR_COUNT_OFFSET_CONGRUENCE_RELATIONS_WITH_BOUNDED_COMPONENTS__PARIKH_COMPOSE_IS_COMMUTATIVE_AND_IDENTIFIES_AB_WITH_BA_SO_IT_DISCARDS_THE_ORDER_REQUIRED_BY_GENERAL_LANGUAGE_PREDICTION__ADDING_POSITION_SOURCE_OR_ENDPOINT_VARIABLES_RESTORES_ORDER_ONLY_BY_PRESERVING_OCCURRENCE_INTERFACES_OR_GROWING_CONSTRAINTS__FINITE_UNION_DOES_NOT_MEAN_BOUNDED_SIZE_AND_IRREGULAR_FINITE_FACTS_CAN_REQUIRE_ONE_BASE_OR_DISJUNCT_PER_FACT__ARITHMETIC_COORDINATES_DO_NOT_CREATE_SEMANTIC_PREDICATES_OR_BINDINGS_AND_FULL_GLIM_CHARACTER_INTEGERS_ARE_TOKEN_ID_BIJECTIONS_WHILE_NUMERIC_ORDER_ADDITION_AND_MODULO_ARE_NOT_INVARIANT_TO_ENTITY_RENAMING__GENERAL_PRESBURGER_PROJECTION_AND_DECISION_HAVE_SEVERE_WORST_CASE_COMPLEXITY__SEMILINEAR_SUPPORT_DOES_NOT_SUPPLY_NEXTCHOICE_WEIGHTS_STRUCTURE_LEARNING_OR_CAUSAL_CREDIT__THE_ROUTE_REDUCES_TO_FIXED_DIMENSION_ADDITIVE_COUNTS_MARKOV_CTW_LCC_OR_AN_OCCURRENCE_LEDGER__NO_NEW_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE`

상태는 `NEW_SEMILINEAR_COUNT_COMPOSE_POSITIVE__ORDER_AND_BINDING_COLLAPSE__CYCLE289_REPEAT__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 306

straight-line grammar·LZ/grammar-compressed raw GLIM tape와 compressed random access를 감사한다. semilinear counts가 버린 exact order를
되살리되 repeated substrings/subtrees를 공유해 raw history와 relation evidence를 sublinear physical bytes로 보존하고 current query가
compressed tape를 직접 읽을 수 있는지 확인한다.

다음이면 즉시 닫는다.

- exact tape compression만 하고 semantic query constructor가 없으면 F7 episodic ledger다.
- incompressible/irregular natural relation에서 grammar가 linear면 저장 하한을 못 넘는다.
- random access는 position query만 답하고 entity/relation query를 못 만들면 주소 birth가 없다.
- online update·segment Compose가 recompression 또는 global dictionary를 요구하면 고정 predictive state가 아니다.
- canonical GLIM보다 byte/token stream이 더 잘 압축되면 GLIM 소유권이 없다.
