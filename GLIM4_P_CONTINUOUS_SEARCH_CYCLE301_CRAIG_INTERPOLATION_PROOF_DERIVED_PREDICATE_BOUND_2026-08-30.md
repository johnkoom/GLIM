# GLIM4-P continuous search — Cycle 301

## 주제

Craig interpolation·proof-derived predicate abstraction이 Cycle 300의 split-predicate birth 공백을 메워, raw GLIM execution과 future-law contradiction에서 compact semantic state predicate를 자동 생성할 수 있는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  prediction error가 state split 필요성은 보여도 어떤 compact predicate로 split할지 주지 않는다.

후보의 직접 메커니즘:
  infeasible future trace의 refutation proof에서 과거와 미래가 공유해야 할 최소 boundary formula를
  interpolant로 추출해 새 symbolic state predicate로 등록한다.

직접 측정값:
  interpolant formula size, shared-boundary information, exact future exclusion,
  sequential Compose, arbitrary relation Read, TRUE 대 SHUFFLE/TOKEN 소유권.

성공 시 달라지는 것:
  suffix identity·vector learner 없이 proof가 필요한 state variable을 자동 생성한다.

범위 보존:
  program verification 자체가 아니라 predictive-state predicate birth를 직접 감사한다.
```

## 성공 원리에서 유도한 최강 가설

```text
성공 원리 A:
  LCC처럼 결과를 바꾸지 않는 proof-certified invariant만 압축에 쓴다.

성공 원리 B:
  미래오차가 실제로 의존한 과거 증거만 boundary state에 남긴다.

사용하는 GLIM 근본 구조:
  GLIM bit program과 prefix-free legal grammar를 Boolean transition formula로 직접 쓴다.

새 상태 불변량:
  boundary interpolant I는 past formula A가 함의하고 forbidden future B와 양립 불가능하며,
  A와 B가 공유하는 boundary symbol만 사용한다.

고유 예측:
  작은 bit-native I가 관측하지 않은 legal GLIM contexts에서도 필요한 predictive distinction을 보존한다.

가장 싼 반례:
  natural prediction event가 satisfiable이거나 shared symbol이 parser state뿐이면 semantic predicate를 만들 수 없다.
```

## 문헌상 실제 양성

`A and B`가 unsatisfiable일 때 Craig interpolant `I`는 다음을 만족한다.

```text
A => I
I and B is unsatisfiable
vocab(I) subset vocab(A) intersection vocab(B)
```

즉 refutation proof는 infeasible path를 막는 boundary predicate를 자동 생성할 수 있다.

- McMillan의 lazy abstraction은 refuted program path에서 interpolant sequence를 만들고 on-demand abstraction을 강화한다. device-driver benchmark에서 predicate-abstraction 계열 대비 큰 speedup을 보고했다: https://mcmil.net/pubs/CAV06.pdf
- SAT-based model checking에서 path interpolation은 prefix/suffix trace formula의 interpolant sequence가 inductive해야 하며, 임의 interpolant 집합이 자동으로 이 성질을 갖는 것은 아니다: https://arxiv.org/abs/1212.4650
- stochastic Boolean interpolation도 symbolically represented MDP와 probabilistic safety/reachability formula가 주어지면 SSAT refutation에서 generalized interpolant를 만들 수 있다: https://arxiv.org/abs/1206.4444
- piecewise-linear quantitative interpolation은 주어진 quantities `f |= g`에서 strongest/weakest quantifier-free interpolant를 구성할 수 있지만, 입력 theory와 shared free variables를 전제로 한다: https://arxiv.org/abs/2501.15156

따라서 **주어진 논리·transition semantics·불가능성 proof에서 필요한 boundary assertion을 자동 추출하는 것**은 진짜 양성이다.

## 결정적 정보 경계

### 1. interpolant는 새 shared variable을 발명하지 않는다

Craig 조건은 `I`가 `A`와 `B`에 공통으로 등장하는 nonlogical symbol만 쓰도록 강제한다. `Z`가 boundary shared variables라면 모든 interpolant는 `I(Z)`다.

두 histories `h1,h2`가 같은 `Z` assignment를 만들면 어떤 `I(Z)`도 둘을 구별할 수 없다. 따라서 interpolant가 보존할 수 있는 cross-boundary information은 **이미 공급된 Z가 보존한 정보**를 넘지 못한다.

GLIM 경계에서 가능한 Z는 다음뿐이다.

```text
GLIM-C parser/choice state만 공유 -> 240/59 local orthographic state
전체 raw history bits 공유       -> lossless history ledger
suffix/count features 공유        -> CTW/CSSR/predictive quotient
entity/relation variables 공유     -> supplied semantic schema/parser
learned continuous variables 공유  -> generic vector/body
```

interpolant는 기존 variables의 새 Boolean formula를 만들 수는 있지만, missing semantic address variable 자체를 창조하지 않는다.

### 2. natural prediction error에는 refutation이 없다

program path interpolation은 error path trace formula가 unsatisfiable하다는 proof를 사용한다. 말뭉치에서 관측된 legal next bit는 실제 feasible event다. 모델이 낮은 확률을 줬어도 `past and observed_future`는 satisfiable하다.

`probability < threshold`를 contradiction으로 만들려면 true transition probability model과 threshold property가 먼저 필요하다. empirical count로 이를 대신하면 statistical test·suffix state splitting인 Cycle 300/CSSR로 돌아간다.

SSAT·quantitative interpolation도 이 경계를 없애지 않는다. symbolically represented MDP나 piecewise-linear quantity가 입력으로 주어져야 하며, raw text에서 그 state/transition assertion language를 학습하지 않는다.

### 3. query-specific proof summary는 일반 predictive state가 아니다

interpolant는 특정 forbidden suffix/property `B`를 막도록 만들어진다. 다음 글자·미래 query가 달라지면 필요한 `I_B`도 달라질 수 있다.

- query마다 interpolant를 저장하면 property/rule ledger다.
- 모든 future query를 동시에 보존하는 하나의 summary를 요구하면 predictive right congruence다.
- future query가 온 뒤 과거 proof를 다시 만들면 raw history/proof DAG를 보존해야 한다.

따라서 current query로 선택 계산한다는 점은 양성이지만 query-independent online State와 arbitrary past Read를 동시에 주지 않는다.

### 4. compactness는 자동 보장되지 않는다

interpolant는 유일하지 않고 proof system과 partition에 따라 강도·크기가 달라진다. path collections에는 별도의 inductive interpolation 조건이 필요하다. quantitative variable elimination의 알려진 일반 upper bound도 quantifier 수에 대해 매우 클 수 있다.

작은 proof가 있는 structured program에서는 공학 이득이 가능하지만, natural future laws에 작은 GLIM-native separator formula가 존재한다는 증거는 없다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  supplied shared boundary variables Z + accumulated interpolant formula/rule bank.
  Z가 의미를 담지 않으면 state도 담지 못하며 rule bank는 query 수와 함께 성장할 수 있다.

Write(address,value):
  refutation proof에서 I(Z)를 추출해 predicate를 쓴다.
  arbitrary occurrence address와 content를 분리해 쓰는 메커니즘은 없다.

Compose(S_A,S_B):
  program trace에서는 inductive interpolant sequence를 만들 수 있다.
  arbitrary corpus segment Compose는 같은 shared Z와 transition theory가 먼저 있어야 한다.

Read(query,state):
  특정 property/query와 모순되는 path를 배제할 수 있다.
  저장된 여러 relation value 중 현재 query에 맞는 값을 복원하지 않는다.

Credit:
  SAT/SMT/SSAT refutation이 exact proof credit를 준다.
  legal stochastic prediction error는 refutation이 아니어서 credit가 발생하지 않는다.

LegalOutput:
  GLIM-C가 합법성·확률정규화를 담당한다. semantic interpolant와 별개다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM bit와 legal grammar는 bit-precise proof theory에 직접 들어갈 수 있다.
  그 proof가 보장하는 것은 illegal path 제거와 local compiler state다.

형식 계약:
  exact interpolant에는 entailment/refutation과 shared vocabulary가 필요하다.
  path Compose에는 inductive interpolation property가 추가로 필요하다.

공학 경로:
  structured verification에서는 proof-derived predicate가 abstraction 계산을 크게 줄일 수 있다.
  LM에서는 SAT/SMT proof, formula bank, raw-history interface 비용과 small-formula 존재가 미확인이다.

generic 부분:
  Craig interpolation, SAT/SMT/SSAT, predicate abstraction, quantifier elimination.

GLIM 고유분:
  Boolean legal-execution formula뿐이다. token ID도 Boolean encoding할 수 있어 semantic proof 소유권은 없다.

미확인 주장:
  natural nonlocal future law가 canonical GLIM proper-part를 shared vocabulary로 쓰는 작은 interpolant를 갖는다.
```

## 최종 판정

`NEW_CRAIG_INTERPOLATION_PREDICATE_BOUND__A_REFUTATION_PROOF_OF_AN_UNSATISFIABLE_PROGRAM_PATH_CAN_GENERATE_A_BOUNDARY_INTERPOLANT_THAT_PRESERVES_ONLY_THE_SHARED_VOCABULARY_AND_EXCLUDES_THE_FORBIDDEN_SUFFIX__THIS_IS_A_REAL_PROOF_DERIVED_PREDICATE_AND_QUERY_DIRECTED_ABSTRACTION_POSITIVE__THE_INTERPOLANT_CANNOT_INVENT_NEW_SHARED_STATE_VARIABLES_AND_CANNOT_DISTINGUISH_HISTORIES_WITH_THE_SAME_SUPPLIED_BOUNDARY_ASSIGNMENT__GLIM_PARSER_VARIABLES_CARRY_ONLY_ORTHOGRAPHIC_LEGALITY_WHILE_SHARING_RAW_HISTORY_CREATES_A_LEDGER_SHARING_SUFFIX_FEATURES_REDUCES_TO_CSSR_CTW_AND_SHARING_SEMANTIC_OR_LATENT_VARIABLES_SUPPLIES_THE_MISSING_SCHEMA_OR_VECTOR_BODY__AN_OBSERVED_NATURAL_LANGUAGE_CONTINUATION_IS_SATISFIABLE_EVEN_WHEN_ASSIGNED_LOW_PROBABILITY_SO_THERE_IS_NO_REFUTATION_FROM_WHICH_TO_EXTRACT_A_PREDICATE__STOCHASTIC_AND_QUANTITATIVE_INTERPOLATION_STILL_REQUIRE_A_SYMBOLIC_PROBABILISTIC_MODEL_ASSERTION_LANGUAGE_AND_ENTAILMENT__A_QUERY_SPECIFIC_INTERPOLANT_IS_NOT_A_QUERY_INDEPENDENT_ONLINE_STATE_ALL_QUERY_INTERPOLANTS_FORM_A_RULE_LEDGER_AND_A_UNIVERSAL_FUTURE_SUMMARY_IS_THE_PREDICTIVE_RIGHT_CONGRUENCE__INDUCTIVE_PATH_INTERPOLATION_IS_NOT_ARBITRARY_SEQUENTIAL_SEGMENT_COMPOSE__NO_ADDRESS_VALUE_WRITE_NO_QUERY_SELECTIVE_VALUE_READ_AND_NO_NEW_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE`

상태는 `NEW_PROOF_DERIVED_PREDICATE_POSITIVE__SHARED_VOCABULARY_AND_REFUTATION_PRECONDITION__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 302

query-directed partial evaluation·Magic Sets를 감사한다. 하나의 query-independent compact state가 불가능하더라도, current GLIM query가 small symbolic rule program을 뒤로 전파해 필요한 extensional fact만 demand-driven으로 읽는다면 선택 읽기의 계산비를 줄일 수 있다.

다음이면 즉시 닫는다.

- extensional relation facts와 argument identity를 먼저 공급하면 relational ledger다.
- query binding을 만드는 parser/coreference가 필요하면 외부 schema다.
- magic predicate가 computation만 줄이고 fact storage·address birth를 바꾸지 않으면 inference optimization뿐이다.
- rule induction이 ILP/program search이고 자연 GLIM 소유 근거가 없으면 반복이다.
- arbitrary historical value를 답하려면 posting/index scan이 필요하면 query-ledger 경계다.
