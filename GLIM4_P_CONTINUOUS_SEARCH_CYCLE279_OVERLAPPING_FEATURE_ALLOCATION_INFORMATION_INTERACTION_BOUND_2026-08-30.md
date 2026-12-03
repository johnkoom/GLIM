# GLIM4-P 연속 탐색 Cycle 279 — overlapping feature allocation 정보·상호작용 경계

- 날짜: 2026-08-30
- 단계: 문헌·수학·형식·공학 감사
- 실행: 코드 0, 학습 0, CPU/GPU 0
- 종이 후보: `GOFA` (`GLIM Overlapping Feature Allocation`)

## 활성 GOAL 카드

~~~text
활성 GOAL:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 predictive State/Write/Read에 보존하면서,
  동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 general predictor를 찾는다.

Cycle278의 미해결 병목:
  exclusive hard partition과 그 posterior는 sense/task assignment·alignment·route를 보존해야 한다.

이번 직접 질문:
  occurrence 하나가 여러 sparse predictive feature에 동시에 속하게 하면,
  hard sense ID 없이 GLIM proper parts로 동적 behavior를 조립·보존·선택 읽을 수 있는가.

성공 시 달라지는 것:
  polysemy와 compositional behavior를 단일 block 대신 feature subset으로 표현하고,
  canonical GLIM path가 feature birth·Write·Compose·Read의 observable sparse address가 된다.

범위 잠금:
  binary feature matrix, embedding weight matrix, context bitmap, Boolean factorization,
  static subcharacter n-gram을 새 의미기관으로 재명명하지 않는다.
~~~

## 문헌에서 확인한 진짜 양성

feature allocation은 partition과 실제로 다르다. partition에서는 각 object가 정확히 한 class에 속하지만 feature
allocation에서는 여러 feature에 동시에 속을 수 있다. Broderick-Pitman-Jordan은 이를 exchangeable feature probability
function과 feature paintbox로 형식화했다.

Indian Buffet Process(IBP)는 finite row와 unbounded column을 가진 sparse binary matrix의 column-permutation
equivalence class에 prior를 준다.

~~~text
Z[i,k] = 1 iff object/occurrence i possesses feature k.
~~~

Griffiths-Ghahramani의 결과에서 active feature 수 `K+`는 `Poisson(alpha H_N)`, object당 feature 수는
`Poisson(alpha)`, expected nonzero incidence 수는 `N alpha`다. 즉 feature 수를 미리 정하지 않고도 sparse
multi-membership를 만들 수 있다. Thibaux-Jordan의 beta process와 hierarchical beta process는 여러 group이
global feature atoms를 공유하도록 확장한다.

이 양성은 중요하다.

~~~text
partition:          occurrence -> exactly one sense block
feature allocation: occurrence -> sparse set of reusable factors
~~~

그러나 IBP가 정하는 것은 `P(Z)`다. observable `X` 또는 next behavior `Y`가 feature와 어떻게 연결되는지는 별도
likelihood `P(X|Z,A)`가 정한다. 대표 예시는 binary Z와 real weight matrix A를 쓰는 linear-Gaussian latent feature
model이며 posterior inference도 Gibbs/MCMC로 Z와 feature weights를 갱신한다. sparse allocation prior 자체가 semantic
feature content나 query route를 제공하지 않는다.

## 정리 1 — unlabeled feature-allocation 정보하한

`N`개의 구별 가능한 occurrence와 정확히 `K`개의 active, 이름 없는 feature를 생각하자. feature 하나의 history는
`N` occurrence의 비어 있지 않은 subset이므로 가능한 column history 수는

~~~text
M = 2^N - 1.
~~~

column 이름을 quotient하고 duplicate feature history도 허용하면 allocation은 `M`개 history에서 `K`개를 고르는
multiset이다. 따라서 가능한 equivalence class 수는 정확히

~~~text
F(N,K) = binom(2^N + K - 2, K).
~~~

이는 Griffiths-Ghahramani의 history-count vector `K_h` 표현과 같다. 각 feature allocation이 적어도 한 future
query에서 다른 legal answer distribution을 만들면 any exact State+route는 이 class들을 구별해야 한다.

~~~text
bits(State + membership/route residual)
  >= log2 binom(2^N + K - 2, K).
~~~

fixed K에서 주항은 대략 `K N - log2 K!`다. column label permutation은 이미 제거됐지만 occurrence-feature incidence
정보는 남는다. IBP prior는 sparse allocations에 더 짧은 code를 주지만 전체 support를 없애지 않는다. actual total
cost는 다음을 모두 포함한다.

~~~text
-log2 P_IBP([Z])
+ feature atom/value law
+ observation likelihood residual
+ posterior/search cost
+ query route/index.
~~~

또한 IBP 아래 expected incidence 자체가 `N alpha`이므로 sparse라는 말은 fixed-size state를 뜻하지 않는다.

## 정리 2 — allocation prior와 predictive semantics는 별개다

같은 Z에 전혀 다른 next-behavior law를 붙일 수 있다.

~~~text
additive:      logit Y = b + sum_k Z_k a_k
pairwise:      logit Y = b + sum_k Z_k a_k + sum_(k<l) Z_k Z_l a_kl
arbitrary:     P(Y | active feature subset)
~~~

IBP는 이 셋 중 무엇이 맞는지 정하지 않는다. GLIM proper parts를 observed feature set으로 쓰면 membership Z는 싸고
exact해질 수 있다. 하지만 `a_k`, interaction law, exception과 relation route가 실제 predictor다.

1. real `A`를 쓰면 binary latent feature/vector factor model이다.
2. feature-output count를 쓰면 Naive Bayes/class count table이다.
3. conjunction/XOR rule을 search하면 Boolean clause/program induction이다.
4. subset별 free row를 두면 exponential interaction ledger다.
5. neural likelihood를 두면 그 neural body가 의미 predictor다.

따라서 multi-membership는 representational freedom을 주지만 semantic composition law를 공짜로 주지 않는다.

## 정리 3 — additive Aggregate의 XOR 반례

두 binary feature `a,b`가 독립 fair이고 target이

~~~text
Y = a XOR b
~~~

라고 하자. 개별 feature만 조건으로 보면

~~~text
P(Y=1 | a=0) = P(Y=1 | a=1) = 1/2
P(Y=1 | b=0) = P(Y=1 | b=1) = 1/2.
~~~

그러므로 independent per-feature counts나 additive marginal effect는 signal 0이다. pair interaction을 열어야 XOR를
읽는다. `m`-way parity에서는 모든 `m`보다 작은 subset marginal이 uninformative하다. arbitrary feature composition을
보장하려면 high-order clause/circuit 또는 subset ledger가 필요하다.

이는 GLIM C/J/T bits를 여러 feature로 유지하는 것만으로 합성의 의미가 생기지 않는 반례다. canonical legal
composition은 orthographic output을 정하지만 future semantic behavior의 interaction table을 정하지 않는다.

## 정리 4 — feature set은 occurrence-selective route가 아니다

두 source occurrence가 같은 active feature set을 가지면서 payload가 다를 수 있다.

~~~text
Z(source_1) = Z(source_2)
value(source_1) != value(source_2).
~~~

feature Aggregate는 둘을 같은 row로 합친다. later query가 source 1만 요구하면 feature set만으로 선택할 수 없다.
lossless가 되려면 다음 중 하나가 필요하다.

1. occurrence-specific feature,
2. provenance/position label,
3. query-source relation edge,
4. residual exception row.

1은 사실상 occurrence ID column이고, IBP incidence와 feature count가 data와 함께 자란다. 2~4는 route/ledger다.
multi-membership는 polysemy representation을 개선하지만 point-selective address를 대체하지 않는다.

## Compose 반례

segment A와 B가 latent columns을 독립적으로 만들면 feature order는 각각 permutation-invariant다.

~~~text
S_A: local feature u -> payload x
S_B: local feature v -> payload y
~~~

`u`와 `v`가 같은 global feature인지 다른 feature인지 local equivalence classes만으로 정해지지 않으면 merge/separate
두 completion이 다른 future law를 만든다. exact Compose에는 shared global beta-process atom, distinct stable feature
parameter, raw cross-boundary evidence 또는 alignment posterior가 필요하다.

global atom이 있으면 Compose는 가능하지만 atom identity와 payload가 persistent feature ledger다. canonical GLIM
proper-part 이름을 global atom으로 쓰면 alignment는 공짜지만 그 atom은 static form feature이며 semantic occurrence가
아니다. duplicate/coextensive latent columns은 left-ordering으로 이름을 정해도 서로 다른 payload를 구별하지 못한다.

## 가장 강한 종이 후보 GOFA

~~~text
State:
  GLIM-C legal state
  + raw canonical proper-part feature set
  + latent sparse occurrence-feature incidence [Z]
  + feature behavior atoms/interactions
  + occurrence residual and query route.

Write(address,value):
  current occurrence의 raw GLIM features는 deterministic하게 append한다.
  context likelihood로 latent dynamic feature memberships와 behavior weights를 갱신한다.
  distinct payload는 occurrence route가 있어야 쓸 수 있다.

Compose(S_A,S_B):
  named canonical form-feature counts는 add/union할 수 있다.
  anonymous latent feature columns은 global atom/alignment posterior 없이는 exact merge되지 않는다.

Read(query,state):
  active feature weights를 additive/Boolean interaction law로 합성해 legal choice score를 낸다.
  같은 feature set의 여러 occurrence 중 하나를 고르는 selective Read는 별도 route를 요구한다.

Credit:
  next legal-choice loss로 membership, feature law와 interactions를 update한다.
  posterior inference/search/exception bits를 total prequential cost에 포함한다.

LegalOutput:
  composed score를 GLIM-C legal branches 위에서 공동 normalize한다.
  canonical output legality가 latent feature semantics를 정하지는 않는다.
~~~

## 과거 실패 계열 환원

| GOFA 구성 | 가까운 계열 | 같은 실패 원인 |
|---|---|---|
| sparse binary incidence Z | Cycle231 context bitmap | incidence graph/posting ledger |
| learned feature weight A | Cycle113 associative matrix | vector/matrix constraint memory |
| latent Boolean factors | Cycle246/257 | factorization 비식별과 route 부재 |
| sparse support discovery | Cycle259 | surface-symbol shortcut과 two-sided route 부재 |
| feature Aggregate | Cycle228 | same-feature content 평균 손실 |
| posterior over Z | Cycle278 | hypothesis/belief state와 cross-segment coupling 성장 |
| proper-part unary effects | 기존 subcharacter/count 계열 | local morphology/OOV 양성만 확인 |

IBP의 multi-membership는 partition과 비동형인 표현 양성이지만, GLIM에 대입한 State/Write/Read는 이미 닫힌
binary incidence, factor matrix, Aggregate 또는 ledger 계열이다.

## 근본·형식·공학 카드

~~~text
근본 구조:
  canonical GLIM C/J/T·proper-part는 surface form의 sparse observed feature set과 legal composition을 제공한다.
  dynamic sense/relation feature membership은 compiler trace에 직접 나타나지 않는다.

형식 계약:
  feature-column permutation을 quotient해도 incidence class는 binom(2^N+K-2,K)개다.
  semantic interaction과 cross-segment atom alignment를 보존해야 exact Write·Compose·Read가 닫힌다.

공학 경로:
  sparse set/bitset 연산은 dense embedding보다 싸게 만들 수 있다.
  그러나 IBP expected incidences는 N alpha이고 latent Z, feature atoms, interaction weights,
  MCMC/approximation, residual과 route의 total bytes/latency를 함께 센다.

generic 부분:
  IBP, beta process, exchangeable feature allocation, sparse binary matrix factorization,
  additive/linear-Gaussian likelihood, Gibbs/MCMC, Boolean feature interaction.

GLIM 고유 가능분:
  canonical proper parts가 controls보다 dynamic feature incidence와 interaction residual을 줄이고,
  동일 raw path가 source Write와 later query Read의 sparse two-sided key가 되는 부분.

미확인:
  natural high-mass nonlocal behavior에 그런 GLIM-owned overlapping feature law가 존재하는가.
~~~

## matched TRUE/SHUFFLE/TOKEN 관문

~~~text
공통:
  동일 occurrence boundaries/context, feature count K+, total incidences,
  interaction order/circuit size, posterior search, atom/payload, route/index/residual budget.

TRUE:
  canonical GLIM proper-part set이 observed feature seed와 interaction address.

SHUFFLE:
  code length, feature degree, exposure, hierarchy/group-size multiset이 같은 permuted features.

TOKEN:
  동일 raw character/subsequence identity와 용량의 sparse feature allocator.

필수 성공:
  far legal-choice affected mass >= 5%
  TRUE local/body gain >= 0.05 BPC
  TRUE - max(SHUFFLE,TOKEN) >= 0.03 BPC
  law+Z+atoms+interactions+posterior+route 총 prequential bits 감소
  query-remove/feature-permute/content-permute 절제가 예상대로 붕괴
~~~

현재 proper-part nonlocal evidence는 fragment graph의 `+0.009771/+0.012238 BPC` 등 관문보다 작다. IBP 문헌은
GLIM TRUE 대 controls나 raw text의 two-sided route를 측정하지 않았다. 실행할 후보가 아니다.

## 최종 판정

~~~text
State       = MULTI-MEMBERSHIP VALID / BINARY INCIDENCE AND FEATURE LAW GROW
Write       = FORM FEATURES PASS / DYNAMIC SEMANTIC MEMBERSHIP AND ROUTE UNRESOLVED
Compose     = NAMED FORM ATOMS PASS / ANONYMOUS LATENT FEATURE ALIGNMENT FAIL
Read        = ADDITIVE AGGREGATE PASS / INTERACTION AND OCCURRENCE SELECTIVITY FAIL
Credit      = GENERIC BAYES/NLL UPDATE PASS / FEATURE SEMANTICS NOT IDENTIFIED
LegalOutput = PASS_BY_GLIM-C

overlapping feature allocation = VALID_NONPARTITION_POSITIVE
IBP prior creates semantic interaction law = FALSE
sparse allocation gives fixed state = FALSE
new GLIM-owned state invariant = NONE
READY_FOR_APPROVAL = NO
~~~

판정문:

~~~text
NEW_OVERLAPPING_FEATURE_ALLOCATION_INFORMATION_AND_INTERACTION_BOUND__EXCHANGEABLE_FEATURE_ALLOCATIONS_STRICTLY_GENERALIZE_PARTITIONS_BY_ALLOWING_EACH_OCCURRENCE_TO_POSSESS_MULTIPLE_FEATURES__THE_IBP_DEFINES_A_PRIOR_OVER_COLUMN_PERMUTATION_CLASSES_OF_SPARSE_BINARY_INCIDENCE_MATRICES_WITH_UNBOUNDED_FEATURE_COUNT__FOR_N_OCCURRENCES_AND_K_ACTIVE_UNLABELED_FEATURES_WITH_DUPLICATES_ALLOWED_THERE_ARE_BINOMIAL_2_TO_N_PLUS_K_MINUS_2_CHOOSE_K_ALLOCATION_CLASSES_AND_QUERY_DISTINCT_CLASSES_REQUIRE_THE_CORRESPONDING_LOG2_INFORMATION__IBP_SPARSITY_HAS_EXPECTED_N_ALPHA_NONZERO_INCIDENCES_NOT_FIXED_STATE__THE_ALLOCATION_PRIOR_DOES_NOT_DEFINE_THE_OBSERVATION_OR_BEHAVIOR_LIKELIHOOD__ADDITIVE_FEATURE_EFFECTS_FAIL_ON_XOR_AND_GENERAL_HIGH_ORDER_COMPOSITION_REQUIRES_CLAUSES_CIRCUITS_OR_SUBSET_LEDGER__IDENTICAL_FEATURE_SETS_DO_NOT_SEPARATE_OCCURRENCE_PAYLOADS__LATENT_COLUMNS_REQUIRE_CROSS_SEGMENT_ATOM_ALIGNMENT__GLIM_PROPER_PARTS_SUPPLY_STATIC_FORM_FEATURES_BUT_NO_DYNAMIC_SEMANTIC_MEMBERSHIP_OR_TWO_SIDED_ROUTE__NO_READY_CANDIDATE
~~~

상태는 `NO_NEW_HYPOTHESIS__IBP_FEATURE_MATRIX_REPEAT__NO_READY_CANDIDATE`다. 코드·학습·CPU/GPU를 열지 않는다.
partition의 exclusivity를 제거한 양성은 보존하지만 current GLIM candidate는 binary incidence/feature-law ledger 반복이다.

## 다음 비동형 감사

unary feature membership를 버리고 relation tuple/edge 자체를 기본 관측단위로 두는 **relational exchangeability**와
sparse graphex/hypergraph law를 감사한다. 이는 object-feature matrix가 아니라 multi-object relation structure를 직접
모델링하는 비동형 방향이다.

~~~text
다음 질문:
  exchangeable relation tuples 또는 sparse graph random measure가
  unary semantic features와 occurrence-specific columns 없이 dynamic relation을 직접 Write·Compose·Read하는가.

비동형 관문:
  - relation arity와 endpoint correspondence를 source law가 실제로 정의
  - entity IDs/edge endpoints가 raw GLIM에서 supplied되지 않아도 되는지 검사
  - graphon latent vectors, SBM block, edge ledger 반복 여부 선검사
  - segment union 뒤 cross-boundary edges와 query route의 exact Compose
  - TRUE proper parts가 TOKEN/SHUFFLE보다 endpoint/edge residual을 실제로 감소
~~~

핵심은 unary feature incidence를 relation edge로 바꾸는 것만이 아니라, raw GLIM prefix에서 edge endpoint와 later query가
공동식별되는지다.

## 1차 출처

- Griffiths, Ghahramani, *The Indian Buffet Process: An Introduction and Review*:
  https://www.jmlr.org/papers/v12/griffiths11a.html
- Thibaux, Jordan, *Hierarchical Beta Processes and the Indian Buffet Process*:
  https://proceedings.mlr.press/v2/thibaux07a.html
- Broderick, Pitman, Jordan, *Feature Allocations, Probability Functions, and Paintboxes*:
  https://arxiv.org/abs/1301.6647

## 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE113_STRUCTURED_ASSOCIATIVE_MEMORY_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE228_RELATION_TYPE_AGGREGATE_REPEAT_BLOCK_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE231_BINARY_CONTEXT_SET_SEMANTICS_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE246_GROUP_TESTING_ADDRESS_AFTER_COMPRESSION_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE257_COORDINATED_COEDIT_FACTOR_IDENTIFIABILITY_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE259_STRUCTURAL_SPARSITY_SURFACE_SHORTCUT_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE278_IDENTITY_FREE_SOFT_PARTITION_RECURSIVE_CLOSURE_BOUND_2026-08-30.md`
