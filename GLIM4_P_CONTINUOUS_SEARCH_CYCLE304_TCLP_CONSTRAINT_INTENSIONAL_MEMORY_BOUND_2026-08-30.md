# GLIM4-P continuous search — Cycle 304

## 주제

constraint logic programming·attributed variables·constraint tabling이 distinct ground relation answer를 전부 저장하지 않고,
작은 domain/equality/finite-state constraint로 raw GLIM의 동적 의미관계를 무손실 보존·합성·선택 읽을 수 있는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

GOAL의 현재 미해결 병목:
  query-driven execution은 가능하지만 relation facts와 call-answer tables가 corpus와 함께 자란다.

후보가 병목을 바꾸는 직접 메커니즘:
  many ground tuples를 하나의 symbolic constraint solution set으로 저장하고 projection·entailment로 중복을 제거한다.

GOAL 진전을 판정할 직접 측정값:
  exact denotation, constraint formula bytes, realization residual bits, projected table bytes, solve latency,
  segment Compose, probabilistic next-choice mass, TRUE 대 SHUFFLE/TOKEN.

성공 시 GOAL에서 달라지는 것:
  EDB tuple 수가 늘어도 low-description constraint law와 bounded interface만 보존한다.

응용·외부검증·활용처로 우회하지 않았다는 근거:
  constraint solver 성능 자체가 아니라 GLIM semantic State/Write/Compose/Read의 무손실 기억량을 직접 감사한다.
```

## 사용자 지시 잠금

```text
목표:
  raw GLIM 실행구조를 소실하지 않는 고유 일반 예측상태를 찾는다.

반드시 지킬 것:
  성공원리에서 가설을 유도하고 근본 구조·형식·공학·TRUE/SHUFFLE/TOKEN을 함께 본다.

하면 안 되는 것:
  Cycle282 local-constraint 하한, BDD/PSDD, factor graph, ILP, exact ledger를 이름만 바꿔 재실험하지 않는다.

이번에 허가된 범위:
  문헌·수학·기존 산출물의 이론감사만 한다. 코드·학습·CPU/GPU 실행은 하지 않는다.
```

## 성공 원리에서 유도한 최강 가설

```text
검증된 성공 원리 A:
  LCC처럼 answer를 바꾸지 않는 exact invariant가 있을 때만 저장을 줄인다.

검증된 성공 원리 B:
  RAPI/SLG처럼 current query에 필요한 관계만 선택 읽는다.

사용하는 GLIM 근본 구조:
  GLIM-C legal choice와 초·중·종 proper-part를 discrete constraint variables/domain으로 직접 유지한다.

지켜야 할 형식 계약:
  constraint denotation은 원래 ground relation과 정확히 같고, legal output mass는 1이며,
  `S(A ++ B)=Compose(S(A),S(B))`에서 interface variable identity를 잃지 않는다.

예상하는 공학적 이점과 실측법:
  many tuples가 interval/equality/congruence formula 하나로 합쳐질 때 physical bytes와 touched answers를 줄이고,
  같은 CPU/GPU에서 projection·entailment·query latency를 함께 잰다.

현재 병목:
  raw next-loss가 predicate, variables, domain law와 cross-boundary correspondence를 생성하지 않는다.

제안하는 새 상태 불변량:
  ground answer 집합의 exact symbolic solution-set formula C(X), modulo logical equivalence.

성공 원리에서 그 불변량이 나오는 인과 사슬:
  exact duplicate elimination -> logically equivalent answers share one formula -> query projects only interface variables
  -> structured relation family라면 tuple ledger보다 작은 state.

과거 성공을 넘어서는 고유 예측:
  natural GLIM relation answers가 TOKEN/SHUFFLE보다 짧은 canonical constraints로 exact 표현되고,
  corpus가 커져도 formula+interface residual이 sublinear다.

가설을 가장 싸게 죽일 반례:
  같은 formula 아래 query-distinct realized worlds가 많거나 arbitrary tuple set에 disjunction 하나씩 필요하면
  Cycle282의 `log2 |C|` realization 하한과 exact ledger로 환원된다.
```

## 문헌상 실제 양성

CLP는 ground value를 즉시 열거하지 않고 variable과 constraint store를 함께 실행한다. Jaffar와 Lassez의 CLP scheme은
logic programming을 constraint domain과 solver로 일반화한다:
https://doi.org/10.1145/41625.41635

Tabled CLP에서 실제 압축을 만드는 핵심은 다음이다.

```text
projection: tabled call/answer와 무관한 variables를 existentially 제거한다.
entailment: 새 call/answer의 solution set이 기존 것에 포함되면 중복 계산·저장을 피한다.
canonicalization/compaction: 동치이거나 더 일반적인 constraint answer로 여러 ground answers를 대표한다.
```

TCHR은 ordinary database의 atomic value 대신 constraint variable과 range를 저장하면 explicit enumeration보다 작아질 수 있고,
answer-set compaction을 일반화할 수 있음을 보인다. 예를 들어 `p(a,X)`가 이미 있으면 그 solution set에 포함되는 `p(a,b)`는
별도 answer로 저장하지 않아도 된다: https://arxiv.org/abs/0712.3830

Mod TCLP는 projection과 entailment가 termination·soundness·completeness에 직접 관여함을 형식화하고 difference constraints,
CLP(Q), CLP(R), finite-lattice equations에 solver interface를 구현했다:
https://arxiv.org/abs/1809.05771

따라서 **실제 answer relation이 작은 constraint family 안에 있을 때 하나의 intensional formula가 많은 assignments를 exact하게
대표하고 query-specific projection으로 읽는 것**은 진짜 비벡터 양성이다.

## 결정적 정보 경계

### 1. solution-set description과 realized relation memory는 다르다

constraint `C(X)`는 가능한 assignments의 집합 `Sol(C)`를 표현한다. 현재 세계가 그중 어느 assignment인지 later point query가
구별해야 한다면 State는 그 선택을 추가로 보존해야 한다.

```text
bits(State + route) >= ceil(log2 |query-distinct realizations consistent with C|)
```

이는 Cycle282가 이미 증명한 일반 하한이다. sparse constraint, attributed variable, CHR store, projection이라는 구현 이름은
이 하한을 바꾸지 않는다.

더 직접적으로 domain `D`의 k-ary relation은 `2^(|D|^k)`개다. L-bit constraint description은 최대 `2^L`개의 서로 다른
relations만 구별한다. 따라서 arbitrary relation을 모두 exact 표현하려면 어떤 relation에는

```text
L >= |D|^k
```

bit가 필요하다. constraint language가 arbitrary disjunction을 허용하면 표현은 가능하지만 irregular tuple마다 clause가 늘고,
허용하지 않으면 일부 relation을 표현하지 못한다.

### 2. 큰 압축은 supplied low-description relation family에서만 나온다

interval `0 < X < 10`, affine equality, difference constraints, finite-lattice order처럼 target relation이 solver domain에 맞으면
하나의 식이 많은 values를 대표한다. 이것은 명확한 조건부 양성이다.

하지만 raw natural text의 entity, cause, reference, topic 관계가 GLIM 초·중·종 bit 위의 interval/equality/congruence family라는
증거는 없다. full character GLIM은 token ID와 bijective하며 semantic relation의 algebraic description length를 자동 줄이지 않는다.
GLIM legality와 jamo compatibility는 작은 constraint로 표현되지만 그것은 이미 GLIM-C compiler가 담당하는 orthography다.

### 3. variable·domain·constraint vocabulary가 먼저 필요하다

CLP clause는 predicate symbols, variables, value domain과 primitive constraint symbols가 이미 정의돼 있어야 한다.
attributed variable은 unbound variable에 solver state를 붙이고 unification을 가로채는 구현 장치이지, raw bitstream에서
`entity`, `source`, `value`, `same-as` 역할을 발명하지 않는다.

raw next-loss에서 constraint structure를 학습하려면 다음 중 하나다.

```text
fixed hand-supplied templates -> schema/parser oracle
finite certificate search     -> RAPI/ILP/program search
learned continuous features   -> generic vector/body
tuple별 disjunction           -> exact relation ledger
```

Cycle84/85의 RAPI search bound를 constraint syntax로 다시 쓰는 것은 새 birth mechanism이 아니다.

### 4. projection·entailment는 공짜가 아니며 exactness 조건이다

TCLP가 call/answer를 안전하게 합치려면 solver가 satisfiability, projection, entailment와 constraint-store encoding을 제공해야 한다.
projection은 `exists Y . C(X,Y)`를 X 위의 exact formula로 바꾸는 quantifier elimination이다. domain에 따라 결과가 커지거나 계산이
비쌀 수 있다. entailment도 일반 constraint language에서는 고비용이며 approximation은 soundness·completeness·termination 중 일부를
바꿀 수 있다.

2020 full TCLP 이론도 constraints가 termination에 직접 영향을 주고 projection variants가 correctness/completeness를 바꾼다고
명시한다: https://arxiv.org/abs/2009.14430

따라서 formula bytes만 세고 solver time, intermediate store, table index와 proof/dependency bytes를 빼면 공학 판정이 아니다.

### 5. segment Compose에는 shared variable identity가 필요하다

segment summaries가 각각 `C_A(X,U)`와 `C_B(V,Y)`를 가질 때 cross-boundary relation은 U와 V가 같은 interface인지, 어떤 mapping으로
연결되는지 알아야 한다.

```text
Compose = project_X,Y ( C_A(X,U) and Link(U,V) and C_B(V,Y) )
```

`Link`를 공급하지 않으면 SAME/DIFFERENT world를 구별하지 못한다. occurrence ID를 보존하면 endpoint ledger이고, raw text를 다시
보면 replay이며, 모든 possible link를 disjunction으로 남기면 constraint store가 ambiguity와 함께 자란다.

또한 alternative facts의 union은 conjunction이 아니라 disjunction이다. repeated union·projection에서 formula/BDD size가 커질 수 있고,
작은 canonical result가 항상 존재한다는 보장은 없다.

### 6. 가능집합은 next-choice 확률분포가 아니다

constraint는 legal/possible assignments를 표시한다. GLIM next-choice에는 각 legal branch의 normalized probability가 필요하다.
`Sol(C)` 안을 uniform으로 둘 이유는 없으며 arbitrary empirical probability에는 region별 count/weight가 필요하다.

weighted constraint regions가 많아지면 probabilistic circuit/provenance ledger이고, exact marginalization은 model counting 또는
solver-specific integration을 요구한다. Credit도 어떤 future error가 어느 constraint clause/weight를 수정할지 별도 학습법이 필요하다.

### 7. GLIM ownership 하한

canonical GLIM proper-part가 줄일 수 있는 것은 legal Hangul form과 일부 형태군이다. 기존 natural 소유 신호는 QOR 약
`+0.00487 BPC`이고, AIA proper-part candidate는 false pairs를 포함했으며 full RAPI가 아닌 Z-only ablation에서 gate를 크게 놓쳤다.
constraint syntax를 붙인다고 적용질량이 늘지 않는다.

같은 observed predicate/facts를 TOKEN/SHUFFLE variables로 재명명해도 CLP projection·entailment는 동일하게 작동한다. TRUE가
formula bytes와 BPC에서 matched controls를 이기기 전에는 generic symbolic compression이다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  constraint program P, domain theory D, solver store C, projected call/answer tables T, interface identities.
  structured relation에는 작을 수 있지만 arbitrary relation의 realization entropy를 제거하지 않는다.

Write(address,value):
  supplied variables와 predicate 아래 primitive constraint를 store에 추가한다.
  raw GLIM에서 semantic address/value roles와 constraint law를 만드는 연산은 없다.

Compose(S_A,S_B):
  shared variable Link를 보존한 conjunction 뒤 existential projection을 한다.
  Link ledger와 projection formula blow-up 없는 compact associative law는 일반적으로 없다.

Read(query,state):
  query variables를 bind하고 propagation·entailment·projection으로 answer solution set을 구한다.
  exact structured domain에서 실제 선택 읽기 양성이다.

Credit:
  solver는 consequences를 계산하지만 constraint/rule/weight를 next-loss로 학습하지 않는다.
  structure learning은 RAPI/ILP/program search이고 probability는 별도 provenance/count weight가 필요하다.

LegalOutput:
  GLIM-C가 합법 branch와 mass 1을 담당한다.
  constraint support만으로 branch probability normalization은 완성되지 않는다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM legal grammar와 jamo proper-part를 discrete variables/constraints로 직접 유지할 수 있다.
  이 양성은 orthographic compiler에 속하며 dynamic semantic relation law를 주지 않는다.

형식 계약:
  exact denotation, solver soundness/completeness, projection·entailment, interface identity,
  probabilistic normalization과 sequential Compose가 모두 필요하다.

공학 경로:
  interval/affine/lattice처럼 낮은 설명복잡도 relation은 ground enumeration을 크게 줄일 수 있다.
  irregular disjunction, quantifier elimination, entailment, attributed-variable store는 serial·branchy하며
  same-device latency/memory/energy 측정 전에는 Transformer 대비 효율을 말할 수 없다.

generic 부분:
  CLP, CHR, attributed variables, TCLP, projection, entailment, constraint solver, answer compaction.

GLIM 고유분:
  legal Hangul support와 proper-part domain뿐이다. semantic constraints와 address birth는 미확인이다.

미확인 주장:
  natural nonlocal relation answers가 canonical GLIM bit variables에서 TOKEN/SHUFFLE보다 짧은
  low-description constraint family를 이루고, query-distinct residual도 bounded하다.
```

## 전체 실패사 환원

```text
새 핵심 연산:
  projected symbolic solution-set formula와 entailment-based answer compaction.

가장 가까운 과거 계열과 파일:
  Cycle282 local constraint realization entropy, Cycle12 BDD/circuit, Cycle30 concept lattice,
  Cycle47 probabilistic circuit, Cycle84/85 RAPI certificate search.

같은 상태 불변량:
  supplied relation family의 rule/formula + query-distinct realization residual.

실패 원인:
  small law description이 actual world/value selection entropy와 address identity를 제거하지 않는다.

이번 제안의 비동형 차이:
  TCLP projection·entailment가 redundant ground answers를 exact하게 subsume하는 operational path를 명시한다.

그 차이를 코드 전에 죽일 반례:
  pairwise incomparable singleton relation facts는 어느 answer도 다른 answer를 entail하지 않아 전부 남는다.
  이를 disjunction 하나로 적어도 literal 수는 fact 수에 비례한다.
```

즉 operational compaction 양성은 새로 명확해졌지만 GOAL의 missing state invariant는 Cycle282 하한과 동형이다.

## 최종 판정

`NEW_TCLP_INTENSIONAL_RELATION_BOUND__GIVEN_A_SUPPLIED_CONSTRAINT_DOMAIN_PROGRAM_VARIABLE_SCHEMA_AND_SOLVER_A_SINGLE_CONSTRAINT_FORMULA_CAN_EXACTLY_DENOTE_MANY_GROUND_ASSIGNMENTS_AND_TABLED_CLP_CAN_USE_PROJECTION_ENTAILMENT_AND_CANONICALIZATION_TO_AVOID_REDUNDANT_CALLS_AND_ANSWERS__THIS_IS_A_REAL_NONVECTOR_INTENSIONAL_RELATION_AND_QUERY_PROJECTION_POSITIVE__COMPRESSION_EXISTS_ONLY_WHEN_THE_OBSERVED_RELATION_BELONGS_TO_A_LOW_DESCRIPTION_CONSTRAINT_FAMILY__A_CONSTRAINT_SOLUTION_SET_DOES_NOT_IDENTIFY_WHICH_QUERY_DISTINCT_REALIZATION_OCCURRED_AND_CYCLE282S_LOG2_CARDINALITY_LOWER_BOUND_REMAINS__ARBITRARY_K_ARY_RELATIONS_OVER_DOMAIN_D_REQUIRE_WORST_CASE_DESCRIPTION_OMEGA_ABSOLUTE_D_TO_THE_K_BITS_OR_ONE_DISJUNCT_PER_IRREGULAR_FACT__CLP_VARIABLES_PREDICATES_DOMAINS_AND_PRIMITIVE_CONSTRAINTS_ARE_INPUTS_NOT_RAW_GLIM_ADDRESS_VALUE_QUERY_BIRTH__EXACT_PROJECTION_IS_QUANTIFIER_ELIMINATION_ENTAILMENT_AND_FORMULA_OR_TABLE_STORAGE_HAVE_DOMAIN_DEPENDENT_TIME_AND_SPACE_COST__SEQUENTIAL_COMPOSE_REQUIRES_CROSS_BOUNDARY_VARIABLE_IDENTITY_AND_LINK_CONSTRAINTS_WHILE_DISJUNCTION_AND_PROJECTION_CAN_GROW__POSSIBILITY_CONSTRAINTS_DO_NOT_SUPPLY_NORMALIZED_NEXTCHOICE_PROBABILITIES_RULE_WEIGHT_LEARNING_OR_CAUSAL_CREDIT__GLIM_C_ALREADY_OWNS_THE_SMALL_ORTHOGRAPHIC_LEGALITY_CONSTRAINT_WHILE_NATURAL_SEMANTIC_RELATIONS_HAVE_NO_PROVEN_GLIM_NATIVE_LOW_DESCRIPTION_DOMAIN__THE_NEW_OPERATIONAL_PATH_REDUCES_TO_CYCLE282_RAPI_ILP_OR_EXACT_LEDGER_OUTSIDE_STRUCTURED_DOMAINS__NO_NEW_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE`

상태는 `NEW_CONSTRAINT_ANSWER_COMPACTION_POSITIVE__CYCLE282_REALIZATION_ENTROPY_BOUND_UNCHANGED__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 305

Presburger arithmetic·semilinear sets를 감사한다. generic constraint라는 이름을 반복하지 않고, GLIM bitstream에서 직접 얻는
integer count·offset·congruence relation이 projection과 concatenation 아래 닫히며 bounded-size semilinear state로 dynamic context를
보존하는지 가장 강한 discrete constraint family 하나로 좁힌다.

다음이면 즉시 닫는다.

- Parikh/count state가 순서·entity binding을 잃으면 bag/count predictor다.
- semilinear components가 observations와 함께 늘면 union-of-linear-sets ledger다.
- predicate/variable roles와 arithmetic coordinates를 공급하면 schema oracle다.
- exact projection·complement formula가 비초등/초다항적으로 커지면 공학 후보가 아니다.
- TOKEN/SHUFFLE도 같은 count/congruence relation을 가지면 GLIM 소유권이 없다.
