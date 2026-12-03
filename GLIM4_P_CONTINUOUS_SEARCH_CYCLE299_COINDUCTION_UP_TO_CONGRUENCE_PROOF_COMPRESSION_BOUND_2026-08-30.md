# GLIM4-P continuous search — Cycle 299

## 주제

coinduction up to congruence·proof compression이 Cycle 298의 pairwise behavioral relation을 작은 GLIM 실행·조립 규칙으로 대체하고, 그 규칙이 의미 상태 생성과 선택 읽기까지 담당할 수 있는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 일반 벡터 전처리로 소실하지 않고,
  동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  raw occurrence에서 의미 state/address를 만들고 여러 관계를 합성 보존한 뒤 query로 골라 읽는 법.

후보의 직접 메커니즘:
  소수의 verified relation equation을 GLIM choice·concatenation context 아래 congruence로 닫아,
  많은 composite predictive state를 작은 coinductive certificate로 대표한다.

직접 측정값:
  reachable composite state 수 대비 certificate rule 수, exact future-law 보존,
  sequential Compose 성립, TRUE 대 SHUFFLE/TOKEN의 rule 재사용률·BPC.

성공 시 달라지는 것:
  pairwise relation table 없이 unseen composed context를 같은 predictive address로 정규화한다.

범위 이탈이 아닌 근거:
  응용 과제가 아니라 predictive state 저장·Compose·Read 비용을 직접 겨냥한다.
```

## 성공 원리에서 유도한 최강 가설

```text
검증된 성공 원리 A:
  LCC처럼 결과를 바꾸지 않는 불변량만 안전하게 압축한다.

검증된 성공 원리 B:
  의미는 말뭉치의 동적 future relation에서 생기며 주소와 내용을 분리해야 한다.

사용하는 GLIM 근본 구조:
  prefix-free executable grammar의 choice·concatenation·legal normalization.

새 상태 불변량:
  p ~ q이면 모든 허용 GLIM context C에서 C[p] ~ C[q]이고 transition derivative도 관계를 보존한다.

고유 예측:
  적은 base equation만으로 관측하지 않은 조립 context의 predictive equivalence를 정확히 유도한다.

가장 싼 반례:
  compiler상 같은 구조 관계를 가진 p,q가 동일 context 뒤 서로 다른 future law를 보이면 semantic congruence가 깨진다.
```

## 문헌상 실제 양성

coalgebra `xi:X -> O x X^A`와 algebraic context closure `cgr`가 적합하게 결합될 때, 작은 relation `R`가

`R subset b(cgr(R))`

를 만족하면 `R`의 pair가 behavioral equivalence에 속한다는 coinductive proof가 가능하다.

- Bonchi & Pous의 HKC는 NFA language equivalence를 on-the-fly determinization과 bisimulation up to congruence로 검사한다. 일부 예에서는 antichain보다 exponential하게 적은 pair를 탐색하고 실험적 개선도 보고했다: https://dl.acm.org/doi/10.1145/2480359.2429124
- Bonchi, Koenig & Kuepper는 weighted automata로 확장했지만 state는 semiring 위 vector이고, 핵심 subroutine은 relation of vectors의 semimodule congruence closure membership이다: https://arxiv.org/abs/1701.05001
- quantitative up-to-context는 bialgebra/distributive-law 조건에서 behavioral metric의 contextual closure를 sound하게 만들 수 있다. 그러나 표준 Wasserstein을 쓰는 probabilistic process algebra에서는 context non-expansiveness가 실패할 수 있음도 지적된다: https://www.cambridge.org/core/journals/mathematical-structures-in-computer-science/article/upto-techniques-for-behavioural-metrics-via-fibrations/ADDA82B70F525BFB54ADA709D1C9532D

따라서 **이미 주어진 transition system의 equivalence proof를 작은 certificate로 압축하는 것**은 진짜 양성이다.

## 결정적 경계

### 1. proof compression은 state birth가 아니다

up-to technique은 `X`, output observation, derivative transition과 base relation candidate가 이미 있을 때 탐색을 자른다. 새 occurrence를 어느 state로 쓸지, 어떤 두 history가 같은 predictive relation인지 생성하지 않는다.

relation equation을 만들려면 다음 중 하나가 먼저 필요하다.

- 모든 future law 비교: causal-state/predictive right congruence
- explicit automaton·transition table: supplied state machine
- pairwise empirical test: suffix/count ledger와 multiple-testing margin
- learned metric: generic vector/partition learner
- external equivalence counterexample: active-learning teacher

### 2. canonical GLIM congruence는 의미 congruence가 아니다

canonical GLIM program은 legal character와 사실상 일대일이다. 같은 decoded character를 만드는 비자명한 여러 program 표현이 없으므로 compiler가 무조건 보장하는 exact congruence는 identity·legal rewrite에 가깝다.

서로 다른 character/string을 semantic equation으로 묶으면 그 동치는 일반 concatenation context에서 보존되지 않는다. 현재 next-law가 같아도 같은 suffix를 붙인 뒤 future law가 달라질 수 있다. 모든 suffix에서 보존되는 관계만 택하면 정의상 Myhill-Nerode/causal-state predictive right congruence로 돌아간다.

### 3. weighted route는 vector를 되돌린다

weighted automata의 congruence closure는 semimodule state, 즉 semiring-valued vector의 선형 결합을 다룬다. 결과가 symbolic certificate여도 predictive law state의 본체는 vector다. GLIM bit가 전처리 뒤 소실되지 않아야 한다는 GOAL의 비벡터 조건을 충족하지 않는다.

### 4. 작은 증명서와 작은 예측기관은 다르다

HKC는 두 이미 주어진 state의 language equivalence를 확인할 때 determinized search 일부를 생략한다. 이것은 corpus 전체를 학습하는 transition model, online current state, output law를 없애지 않는다. 임의 automaton마다 작은 certificate가 존재한다는 보장도 아니다.

규칙 `R`을 predictor의 persistent memory로 쓰면 output/transition row와 rule bank가 필요하다. exact natural-language distinctions가 늘면 `R`도 성장하며, congruence membership·normalization 비용도 rule 수와 term 크기에 의존한다.

### 5. approximate semantic closure는 soundness를 잃는다

empirical next-loss가 가까운 state를 equation으로 추가하면 exact equivalence가 아니므로 congruence closure가 오차를 모든 context로 전파할 수 있다. quantitative up-to-context조차 algebra-coalgebra compatibility와 context non-expansiveness가 필요하다. 자연언어 conditional prediction과 GLIM concatenation에 이 조건이 있다는 증거는 없다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  supplied coalgebra state x + transition/output model + finite equation certificate R + congruence engine.
  R 성장 상한이 없어 fixed predictive state가 아니다.

Write(address,value):
  verified pair equation과 representative output/transition을 쓴다.
  equation address를 발견할 future-law oracle가 없다.

Compose(S_A,S_B):
  sound bialgebra에서는 algebraic context closure가 가능하다.
  자연 sequence의 B behavior는 A의 incoming predictive state에 의존하므로 fixed segment Compose는 증명되지 않는다.

Read(query,state):
  current state를 congruence normal form/class로 줄여 representative output을 읽을 수 있다.
  임의 과거 relation/value를 query로 선택하는 Read가 아니다.

Credit:
  exact derivative/output mismatch는 잘못된 equation을 반증한다.
  raw next-loss만으로 유효한 base equation을 생성하는 credit는 CSSR/partition learning 또는 generic metric이다.

LegalOutput:
  GLIM-C가 exact legal normalization을 보장한다. semantic certificate 생성과 별개다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM choice·concatenation context는 compiler equivalence의 closure에 실제로 쓰일 수 있다.
  그러나 그것이 보장하는 관계는 orthographic legality다.

형식 계약:
  congruence soundness에는 algebra와 transition coalgebra 사이 distributive/compatibility law가 필요하다.
  natural predictive semantics에서 미증명이다.

공학 경로:
  equivalence verification pair 탐색은 크게 줄 수 있다.
  predictor state·transition storage나 arbitrary relation retrieval의 일반 감소 보장은 없다.

generic 부분:
  HKC, coalgebra, automata equivalence, semimodule congruence, rewriting normal form.

GLIM 고유분:
  legal program context와 canonical normalization뿐이며 semantic state birth 소유권은 없다.

미확인 주장:
  자연 말뭉치의 predictive equivalence가 GLIM program algebra 아래 작은 finite basis congruence를 이룬다.
```

## 최종 판정

`NEW_COINDUCTION_UP_TO_CONGRUENCE_BOUND__FOR_AN_ALREADY_SPECIFIED_COALGEBRA_WITH_A_COMPATIBLE_ALGEBRAIC_CONTEXT_BISIMULATION_UP_TO_CONGRUENCE_CAN_CERTIFY_MANY_BEHAVIORAL_EQUIVALENCES_FROM_A_SMALLER_RELATION_AND_HKC_HAS_EXAMPLES_OF_EXPONENTIAL_PROOF_SEARCH_REDUCTION__THIS_IS_A_REAL_EQUIVALENCE_VERIFICATION_AND_PROOF_COMPRESSION_POSITIVE__IT_DOES_NOT_CREATE_THE_STATE_SET_TRANSITION_LAW_OR_BASE_SEMANTIC_EQUATIONS__CANONICAL_GLIM_CONTEXT_CLOSURE_GUARANTEES_ORTHOGRAPHIC_LEGALITY_AND_IDENTITY_NOT_CONTEXT_INVARIANT_NATURAL_LANGUAGE_MEANING__REQUIRING_EQUALITY_UNDER_ALL_FUTURE_SUFFIXES_IS_EXACTLY_THE_SEALED_PREDICTIVE_RIGHT_CONGRUENCE__WEIGHTED_AUTOMATA_EXTENSIONS_OPERATE_ON_SEMIRING_VECTORS__A_SMALL_EQUIVALENCE_CERTIFICATE_DOES_NOT_REMOVE_THE_ONLINE_STATE_TRANSITION_OUTPUT_MODEL_OR_GUARANTEE_A_SMALL_PREDICTOR__APPROXIMATE_EQUATIONS_REQUIRE_NONEXPANSIVE_COMPATIBLE_CONTEXTS_AND_CAN_AMPLIFY_EMPIRICAL_ERROR__THE_RULE_BANK_HAS_NO_RAW_NEXT_LOSS_BIRTH_MECHANISM_NO_ADDRESS_VALUE_WRITE AND_NO_QUERY_SELECTIVE_PAST_READ__SEQUENTIAL_SEGMENT_COMPOSE_REMAINS_INCOMING_STATE_DEPENDENT__NO_NEW_GLIM_OWNED_PREDICTIVE_STATE_INVARIANT__NO_READY_CANDIDATE`

상태는 `NEW_COINDUCTIVE_EQUIVALENCE_PROOF_COMPRESSION_POSITIVE__SUPPLIED_COALGEBRA_AND_CONGRUENCE_ORACLE__NO_STATE_BIRTH__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 300

counterexample-guided abstraction refinement를 감사한다. 외부 equivalence teacher 대신 raw next-bit prediction error가 현재 symbolic abstraction의 **구체적인 spurious merge**를 찾아 필요한 state predicate만 추가한다면, Cycle 299의 base-equation birth와 Cycle 298의 quadratic relation table을 동시에 피할 가능성이 있다.

다음이면 즉시 닫는다.

- counterexample suffix 전체를 저장하면 suffix ledger다.
- split predicate가 fixed suffix/position이면 CTW·decision tree다.
- 모든 future distinction까지 refine하면 causal-state/Myhill-Nerode quotient다.
- predicate를 neural feature가 만들면 vector body다.
- abstraction state가 임의 과거 relation의 address-value Write/Read를 제공하지 못하면 finite predictor 반복이다.
