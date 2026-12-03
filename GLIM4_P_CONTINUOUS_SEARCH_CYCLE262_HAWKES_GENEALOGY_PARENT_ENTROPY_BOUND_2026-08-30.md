# GLIM4-P 연속탐색 Cycle 262 — Hawkes 계보와 개별 parent entropy 경계

작성일: 2026-08-30  
판정: NEW_LAW_LINEAGE_SEPARATION_BOUND__HAWKES_STATISTICS_CAN_IDENTIFY_TYPE_LEVEL_TRIGGER_KERNELS_WHILE_REALIZED_PARENTAGE_REMAINS_AN_UNOBSERVED_CATEGORICAL_VARIABLE__GENEALOGICAL_ADDRESS_REQUIRES_ZERO_PARENT_ENTROPY_OR_GROWING_HYPOTHESES__NO_GLIM_TWO_SIDED_ROUTE__NO_READY_CANDIDATE

~~~text
CODE = NOT_WRITTEN
DATA_DOWNLOAD = NOT_RUN
TRAINING = NOT_RUN
CPU_ORACLE = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
~~~

## 활성 GOAL 카드

~~~text
활성 GOAL:
  raw GLIM 문자-비트와 legal execution/composition을 learner·ledger·predictor의 실제 연산으로 남기면서,
  동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 일반 predictor를 만든다.

현재 미해결 병목:
  RFS/point process는 variable-cardinality source를 표현하지만,
  persistent label 또는 full trajectory hypothesis 없이 event origin을 식별하지 못한다.

후보가 병목을 바꾸는 직접 메커니즘:
  Hawkes cluster representation의 parent-child genealogy를 raw event에서 식별하고,
  parent chain으로 occurrence별 persistent address를 자생시킨다.

GOAL 진전을 판정할 직접 측정값:
  target 이전 prefix에서 개별 event parent posterior entropy가 0이고,
  source와 later query가 같은 genealogical address를 재생성하는가.

성공 시 달라지는 것:
  외부 entity ID·parser·vector similarity 없이 dynamic occurrence의 Write/Compose/Read가 닫힌다.

우회하지 않았다는 근거:
  Hawkes likelihood나 type graph 성능이 아니라 event-level lineage와 GLIM route만 판정한다.
~~~

## 먼저 분리해야 할 두 식별 대상

multivariate linear Hawkes process의 type c에 대한 conditional intensity를 단순화하면 다음과 같다.

~~~text
lambda_b(t)
  = mu_b(t)
  + sum over prior events j of h_(c_j,b)(t-t_j)
~~~

여기에는 서로 다른 두 식별 문제가 있다.

~~~text
law identification:
  background mu와 type-to-type trigger kernel h를 알아내는 문제.

lineage identification:
  realized event i가 background인지, 어느 prior event j의 child인지 알아내는 문제.
~~~

첫 문제가 풀려도 둘째가 자동으로 풀리는 것은 아니다.

## type-level law는 실제로 식별될 수 있다

Bacry와 Muzy는 stationary multivariate Hawkes의 jump correlation과 kernel matrix 사이 Wiener-Hopf
방정식에 unique causal solution이 있음을 보였다. 즉 명시 조건 아래 second-order statistics가
kernel matrix를 결정한다.

Mogensen은 linear Hawkes의 integrated covariance equality와 cluster representation을 이용해
type-level structure identification 결과를 제시했다. 여기서 causal graph의 edge `a -> b`는
kernel `h_(a,b)`가 0이 아닌지, 즉 a-type event가 b-type event intensity를 평균적으로 올리는지를 뜻한다.

따라서 다음 양성은 보존한다.

> 반복 event stream에서 type별 shared temporal influence law를 vector embedding 없이
> count·correlation·kernel로 학습할 수 있다.

이는 learner가 shared relation law를 맡고 ledger가 instance를 맡는 방향과 맞는다. 그러나 논문이 식별하는
것은 event **type 사이의 확률법칙**이지 realized event의 개별 parent pointer가 아니다.

## cluster genealogy는 관측되지 않는다

Hawkes cluster representation에서는 generation-0 immigrant가 tree root이고, 각 event가 kernel에 따라
child events를 낳는다. 하지만 Mogensen의 설명대로 실제 관측에는 event time과 type만 있고 parent-child
line segment와 cluster membership은 없다.

Zhou et al.의 nonparametric Hawkes inference는 이 차이를 식으로 드러낸다. event i의 branching row는
다음 categorical posterior다.

~~~text
P(event i is background)
  = mu(t_i) / [mu(t_i) + sum_(j<i) phi(t_i-t_j)]

P(parent(i)=j)
  = phi(t_i-t_j) / [mu(t_i) + sum_(k<i) phi(t_i-t_k)]
~~~

multivariate case에서는 `phi`가 type-pair kernel로 바뀔 뿐이다. 이 분포는 parameter를 이미 정확히
알아도 일반적으로 point mass가 아니다.

~~~text
if at least two candidate weights are positive:
  H(parent_i | observed event stream, exact parameters) > 0
~~~

표준 positive exponential kernel은 여러 과거 event에 양의 weight를 주고 background도 양수이므로,
parent entropy가 거의 항상 0보다 크다. 이 모델에서는 event i의 이후 child 발생도 i의 time/type에는
의존하지만 i가 누구의 child였는지에는 의존하지 않는다. 따라서 미래 event를 더 보아도 parent pointer가
결정론적으로 복원되지 않는다.

Zhou et al.이 branching matrix를 Gibbs/EM/variational inference로 추론한다는 것은 genealogy를 관측했다는
뜻이 아니다. 오히려 branching structure가 auxiliary latent random variable임을 명시한다.

## entropy 0 조건은 기존 exclusive witness로 환원된다

parent posterior가 0/1이 되려면 event i에서 정확히 한 candidate intensity만 양수여야 한다.

~~~text
unique parent j*:
  phi(t_i-t_j*) > 0
  mu(t_i) = 0
  phi(t_i-t_j) = 0 for every j != j*
~~~

이는 kernel support가 prior events별로 겹치지 않거나, observable mark가 parent 후보를 하나로 제한하는 조건이다.
즉 Cycle217의 two-sided exclusive anchor, Cycle255의 object-separable response, Cycle259의 disjoint parent
support로 돌아간다. 일반 Hawkes genealogy는 이 단서를 새로 만들지 않는다.

## genealogy hash 종이 후보

parent가 유일하다면 event i의 주소를 다음처럼 만들 수 있다.

~~~text
g_i = Hash(g_parent(i), observed_mark_i, sibling_ordinal_i)
~~~

이 주소는 새 event birth 때 생성되고 parent chain을 보존하므로 외부 global schema 없이 open-world
identity를 만들 수 있다. 이 양성 자체는 정확하다. 하지만 parent가 확률변수이면 다음 셋 중 하나다.

1. MAP parent 하나를 고른다: 근거 없는 hard association 오류가 영구 주소에 고정된다.
2. 모든 parent hypothesis를 보존한다: event마다 가능한 genealogy가 분기해 ledger가 증가한다.
3. parent distribution을 평균한다: discrete identity가 사라지고 soft/vector mixture가 된다.

따라서 genealogy hash는 missing parent evidence를 압축하지 못한다.

## Hawkes predictor 자체의 보존·선택 딜레마

Hawkes prediction은 기본적으로 모든 과거 event contribution을 더한다.

~~~text
lambda_b(t) = mu_b + sum_j contribution(j -> b,t)
~~~

이것은 개별 event를 선택 읽는 것이 아니라 additive all-history aggregation이다.

~~~text
general kernel:
  과거 event time/type을 보존해 sum -> event ledger 또는 window scan.

exponential/basis kernel:
  type별 decayed trace로 재귀화 -> 고정크기 vector/SSM state지만 occurrence identity 소실.

top-parent retrieval:
  모든 candidate contribution 비교 -> all-row scan/attention.
~~~

즉 exact lineage를 보존하면 장부가 자라고, 작은 sufficient trace로 합치면 RWKV/decay류의
superposition 간섭으로 돌아간다. kernel 수·basis 수·decay만 조정하는 실험은 F3/F4/F7/F8 반복이다.

## raw GLIM event type에 대입

GLIM-C가 직접 관측시키는 mark는 다음이다.

~~~text
character boundary
legal grammar state
observed choice bit
C/J/T proper-part path
~~~

이를 Hawkes type으로 쓰면 surface choice-event 사이의 temporal excitation law는 학습할 수 있다. OOV에서도
proper-part를 공유하는 장점은 있을 수 있다. 그러나 동일 proper-part를 가진 여러 semantic occurrence는 같은
mark를 쓰며, parent posterior는 occurrence를 구별하지 못한다.

semantic entity/relation mark를 별도로 학습해 넣으면 먼저 parser·clustering·vector representation을 공급한
것이다. raw text의 고정 time grid에서 type/lag kernel만 쓰면 n-gram, temporal cache, decay recurrence의
비벡터 표기이고 GLIM 고유 의미기관이 아니다.

또한 표준 Hawkes의 nonnegative excitation은 어떤 event가 future rate를 높이는 구조다. 언어의 합법 branch는
서로 경쟁하고 negative evidence도 필요하다. legal-choice normalization을 붙일 수는 있지만, 그때 Hawkes는
GLIM-C 앞의 generic score accumulator일 뿐이다.

## 종이 후보 — GLIM Genealogical Hawkes Ledger

~~~text
이름:
  GGHL (GLIM Genealogical Hawkes Ledger)

State:
  GLIM-C legal state
  + type-level trigger kernels/traces
  + event rows (time, mark, value)
  + parent posterior 또는 genealogical hashes.

Write(address,value):
  현재 event의 parent posterior가 point mass이면 parent hash에서 새 address를 파생한다.
  일반 raw stream에서는 background와 여러 prior event가 동시에 양의 weight를 가져 address가 확정되지 않는다.

Compose(S_A,S_B):
  type-level exponential trace는 decay-and-add로 합성 가능하지만 individual lineage를 잃는다.
  lineage를 보존하려면 B event마다 A의 candidate parents를 다시 평가하고 cross-boundary hypotheses를 남겨야 한다.

Read(query,state):
  query가 genealogy label을 직접 운반하면 direct Read한다.
  raw later query는 ancestor hash를 표시하지 않으며 Hawkes score는 모든 compatible ancestors를 합산한다.

Credit:
  next-event likelihood는 shared kernel을 soft responsibility로 학습한다.
  exchangeable candidate parents는 같은 credit을 받아 instance binding이 생기지 않는다.

LegalOutput:
  type-level score를 GLIM-C의 legal branches 안에서 정규화해 probability mass 1을 만들 수 있다.
  이는 genealogy와 query route의 실패를 해결하지 않는다.
~~~

## Compose 반례

segment A에 같은 type의 events `a1,a2`가 있고 segment B의 첫 event b에서 두 kernel weight가 모두 양수라고 하자.

~~~text
P(parent(b)=a1) = p
P(parent(b)=a2) = 1-p
0 < p < 1
~~~

`S_A`를 type trace 하나로 압축하면 a1/a2 identity가 사라진다. 두 event row를 보존하면 B와 합칠 때 두
genealogy를 유지해야 한다. 한 hash만 고르면 `S(A++B)=Compose(S(A),S(B))`의 exact probabilistic state를
보존하지 못한다.

따라서 type-law Compose와 occurrence-lineage Compose를 동시에 작은 상태로 얻지 못한다.

## 근본·형식·공학 카드

~~~text
근본 구조:
  GLIM legal choice event와 proper-part path를 observed Hawkes mark로 직접 사용한다.
  canonical mark는 surface event type이지 semantic parent certificate가 아니다.

형식 계약:
  exact law state는 합성할 수 있으나 lineage는 nonzero parent entropy 때문에 분기한다.
  hard parent는 가역·무손실 state가 아니고, full posterior는 growing hypothesis ledger다.

공학 경로:
  exponential type traces는 O(number_of_types) online update가 가능하다.
  이는 generic recurrence이며 instance Read를 못 한다.
  event-specific parent scoring은 history scan 또는 sparse window/index가 필요하다.

generic 부분:
  Hawkes likelihood, kernel estimation, Granger graph, branching EM/Gibbs, decayed traces.

GLIM 고유분:
  legal event marks와 OOV proper-part sharing이 kernel law를 controls보다 더 짧게 만드는 부분.
  semantic two-sided route에 대한 증거는 없다.

미확인 주장:
  ordinary Korean GLIM stream에 parent posterior를 point mass로 만드는 high-mass endogenous mark가 있다.
~~~

## matched TRUE/SHUFFLE/TOKEN 예측

~~~text
TRUE:
  canonical GLIM choice marks + matched kernel/ledger/hypothesis budget

SHUFFLE:
  shuffled legal marks + same event count and kernel support

TOKEN:
  token/character marks + same parameter and history budget
~~~

generic temporal correlation은 세 arm 모두 학습한다. TRUE 소유권은 canonical proper-part가 parent entropy와
route description length를 동시에 낮추고 nonlocal selective prediction을 개선할 때만 인정한다.

~~~text
필수 미래 gate:
  source/query parent-certificate mass >= 5%
  median parent posterior entropy near 0 before target
  direct row Read accuracy: TRUE > controls
  TRUE - best(SHUFFLE,TOKEN) >= 0.03 BPC
  kernel + event ledger + genealogy hypotheses 총저장 포함
~~~

현재는 parent-certificate mechanism이 없어 실행 단계가 아니다.

## 최종 판정

~~~text
State       = TYPE_LAW_PASS / LINEAGE_GROWS
Write       = FAIL (parent is non-degenerate latent categorical)
Compose     = TYPE_TRACE_PASS / GENEALOGY_FAIL
Read        = FAIL (query has no ancestor certificate)
Credit      = TYPE_LEVEL_PASS / INSTANCE_BINDING_FAIL
LegalOutput = CONDITIONAL_PASS

F1-F14 repetition = NO_NEW_RUN
natural nonlocal certificate mass = NOT_ESTABLISHED
matched TRUE/SHUFFLE/TOKEN ownership = NOT_TESTABLE_BEFORE_ROUTE
READY_FOR_APPROVAL = NO
~~~

판정은 다음과 같다.

~~~text
NEW_LAW_LINEAGE_SEPARATION_BOUND__HAWKES_STATISTICS_CAN_IDENTIFY_TYPE_LEVEL_TRIGGER_KERNELS_WHILE_REALIZED_PARENTAGE_REMAINS_AN_UNOBSERVED_CATEGORICAL_VARIABLE__GENEALOGICAL_ADDRESS_REQUIRES_ZERO_PARENT_ENTROPY_OR_GROWING_HYPOTHESES__NO_GLIM_TWO_SIDED_ROUTE__NO_READY_CANDIDATE
~~~

Hawkes는 vector 없이 shared temporal relation law를 학습하는 양성으로 보존한다. 하지만 개별 occurrence
address와 selective Read를 만드는 core algorithm으로는 닫는다.

다음 비동형 감사는 latent cause model이 아니라 **observable ancestry certificate를 stream 자체에 싣는
coding-theoretic 구조**로 이동한다. synchronization string/tree-code 계열이 constant-alphabet online index를
만드는 성공원리를 확인하되, ordinary GLIM corpus에 추가 symbol 없이 이미 존재하는 certificate인지,
단순 character position·content-address·prefix-free boundary로 환원되는지를 먼저 판정한다.

## 1차 출처

- Bacry and Muzy, *Second order statistics characterization of Hawkes processes and non-parametric estimation*: https://arxiv.org/abs/1401.0903
- Mogensen, *Equality Constraints in Linear Hawkes Processes*, CLeaR 2022: https://proceedings.mlr.press/v177/mogensen22a.html
- Zhou et al., *Efficient Inference for Nonparametric Hawkes Processes Using Auxiliary Latent Variables*, JMLR 2020: https://www.jmlr.org/papers/v21/19-930.html
- Linderman and Adams, *Discovering Latent Network Structure in Point Process Data*, ICML 2014: https://proceedings.mlr.press/v32/linderman14.html
