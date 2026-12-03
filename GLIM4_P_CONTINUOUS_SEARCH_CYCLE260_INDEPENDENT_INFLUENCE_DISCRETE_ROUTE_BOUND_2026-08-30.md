# GLIM4-P 연속탐색 Cycle 260 — 독립 영향방향과 discrete occurrence route 경계

작성일: 2026-08-30  
판정: NEW_IMA_BOUND__ORTHOGONAL_INFLUENCE_REDUCES_CROSSTALK_BUT_GENERAL_GLOBAL_IDENTIFIABILITY_REQUIRES_STRONGER_CONTINUOUS_FIXED_SOURCE_ASSUMPTIONS__DISCRETE_GLIM_BITS_CANNOT_CREATE_OPEN_WORLD_TWO_SIDED_ROUTES__NO_READY_CANDIDATE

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

직전 미해결 병목:
  structural sparsity는 fixed continuous source를 식별할 수 있지만 parent-intersection witness가 필요하고,
  raw GLIM bits에서는 semantic occurrence보다 surface symbol을 먼저 식별한다.

이번 질문:
  sparse/exclusive 관측 없이 source별 영향방향의 독립성만으로 full identifiability가 성립하고,
  그것을 discrete GLIM bit와 variable-cardinality occurrence의 Write/Read route로 옮길 수 있는가.

직접 측정값:
  raw GLIM prefix만으로 새 occurrence의 influence signature를 쓰고,
  later query가 같은 signature를 target 이전에 재생성하여 한 행을 직접 읽을 수 있는가.

범위 이탈 방지:
  연속 latent vector disentanglement나 image manifold recovery를 목표로 바꾸지 않는다.
  IMA는 GLIM-P의 주소 생성·보존·선택 읽기 계약으로만 평가한다.
~~~

## IMA가 실제로 보장하는 것

Gresele et al.의 NeurIPS 2021 IMA는 smooth invertible nonlinear mixing을 둔다.

~~~text
s = (s1,...,sd), independent continuous sources
x = f(s)
J_f[:,i] = source si가 observation에 미치는 local influence
~~~

IMA 조건은 Jacobian의 서로 다른 column이 직교하는 것이다.

~~~text
J_f(s)^T J_f(s) is diagonal
~~~

이는 source별 변화가 observation space에서 서로 간섭하지 않는다는 기하학적 제약이다.
2021 결과는 Darmois construction과 rotated-Gaussian measure-preserving automorphism 같은 큰
비식별 반례군을 배제하고, IMA contrast를 regularizer로 쓸 수 있음을 보였다. 그러나 일반 IMA class의
전역 full identifiability 정리는 주지 않았다.

Buchholz et al.의 NeurIPS 2022 결과는 경계를 더 정확히 나눈다.

~~~text
conformal map:
  Df(s) = lambda(s) O(s)
  모든 influence column이 직교하고 local scale도 같다.
  d >= 2의 명시 조건 아래 global identifiability 결과가 있다.

general OCT / IMA map:
  Df(s)^T Df(s) is diagonal
  column별 scale은 달라도 된다.
  analytic smooth deformation에 대한 local identifiability만 증명됐다.
  global identifiability는 미해결이다.
~~~

즉 `영향방향 직교 = 일반 nonlinear source 완전식별`은 틀리다. 전역 양성은 훨씬 강하고
rigid한 conformal subclass에서 나오며, 일반 OCT에는 제한된 local theorem만 있다.

Ghosh et al.의 2023 manifold 확장은 observation dimension m이 source dimension d보다 큰 경우로
IMA contrast를 확장한다. 독립·등방적으로 뽑은 influence direction은 높은 m에서 고확률로 거의 직교하고,
일부 spurious solution을 계속 배제한다. 그러나 논문 자체도 IMA identifiability를 open question으로 둔다.
관측차원이 커질수록 random direction도 거의 직교하므로, approximate IMA만으로 semantic source를
고르는 고유성이 생기는 것은 아니다.

## 보존할 성공 원리

이번 문헌에서 GLIM에 보존할 양성은 다음 하나다.

> 이미 source와 route가 정의되어 있을 때 각 source의 변화가 서로 다른 local direction을 사용하면,
> update crosstalk를 줄이고 row별 credit을 더 깨끗하게 분리할 수 있다.

이는 주소의 탄생 원리가 아니라 주소가 생긴 뒤의 간섭 억제 원리다. 따라서 향후 후보가 별도 방식으로
occurrence route를 확보한다면, influence overlap을 정규화하거나 collision diagnostic으로 쓰는 것은 유효하다.

## discrete GLIM bit로 옮길 때의 세 갈래

GLIM observation을 B개 canonical bit `x in {0,1}^B`라 하고 latent source i의 counterfactual
finite difference를 다음처럼 둘 수 있다.

~~~text
Delta_i x = x(do(si=1)) - x(do(si=0))  in {-1,0,1}^B
~~~

하지만 passive text에는 같은 문맥에서 si만 바꾼 두 observation이 없다. 그러므로 Delta 자체가
관측량이 아니다. 이를 우회하는 정의는 모두 기존 닫힌 계열로 환원된다.

1. XOR influence를 쓰고 nonnegative dot product를 0으로 만들면 support가 겹치지 않아야 한다.
   이는 Cycle259의 structural sparsity/exclusive-support 조건이다.
2. signed finite difference의 dot product를 쓰면 bit position을 Euclidean vector coordinate로 사용한다.
   이는 vector geometry이며 semantic route가 아니라 code-basis상의 각도를 최적화한다.
3. 여러 문맥의 statistical independence를 쓰면 nonlinear ICA/factor model로 돌아가고,
   intervention 또는 auxiliary variation 없이는 일반 비식별성이 남는다.

따라서 `Jacobian`을 `bit influence`로 이름만 바꿔 IMA 식별정리를 가져올 수 없다.

## open-world cardinality의 차원 상한

B차원 공간에서 서로 직교하는 nonzero influence direction은 최대 B개다.

~~~text
number of mutually orthogonal nonzero routes <= B
~~~

GLIM character code의 B는 고정인데 문서의 live entity/event/relation occurrence 수 K는 가변이고
원칙상 B를 넘을 수 있다. time/site 축을 붙여 ambient dimension을 B*T로 늘리면 각 occurrence에
새 coordinate를 배정하는 셈이므로 그것 자체가 growing occurrence ledger/address다.

즉 직교성은 고정 source 수의 간섭을 줄일 수 있지만, 무한히 태어나는 occurrence의 주소 공간을
상수 크기로 압축하지 못한다. collision을 허용하면 Read의 고유성이 사라진다.

## surface symbol과 legal compiler 경계

한 글자 W의 GLIM code는 deterministic하다.

~~~text
x = GLIM_CODE(W)
~~~

같은 surface symbol은 의미가 달라도 같은 bit finite-difference를 만들 수 있고, 다른 symbol은 같은 의미여도
다른 code direction을 만든다. 따라서 raw bit influence가 가장 직접적으로 분리하는 것은 semantic relation이
아니라 surface choice다. 이는 Cycle259의 surface-symbol shortcut을 제거하지 않는다.

또한 C/J/T와 legality bit는 임의 독립 output이 아니다. GLIM-C의 합법문자 집합 안에서 함께 제약된다.
bit별 influence를 강제로 직교화하면 legal code의 공동변화를 깨뜨릴 수 있고, legal branch 전체 확률을
다시 계산하면 IMA는 predictor가 아니라 내부 regularizer로만 남는다.

## source-side direction은 query-side route가 아니다

IMA가 source i의 observation influence를 식별한다고 가정해도 다음만 얻는다.

~~~text
source si -> local observation direction ui
~~~

GLIM-P가 필요한 것은 다음이다.

~~~text
source evidence -> Write(route_i, value_i)
later query evidence -> Read(route_i)
same route before target
~~~

원 IMA 정리는 later query가 ui를 재생성한다는 법칙, same-type occurrence를 구별하는 instance key,
target 이전 partial observation만으로 route를 고르는 법칙을 주지 않는다. query와 모든 ui를 비교하면
vector similarity/all-row scan이고, exact identity를 쓰면 literal key ledger다.

## 종이 후보 — GLIM Independent Influence Ledger

~~~text
이름:
  GIIL (GLIM Independent Influence Ledger)

State:
  live occurrence row r
  + row별 bit influence signature u_r
  + value/residual ledger
  + GLIM-C legal state.

Write(address,value):
  새 occurrence의 counterfactual legal-output difference에서 u_r를 만들고 row를 쓴다.
  raw passive prefix에는 어느 latent occurrence만 바뀐 것인지와 counterfactual output이 없다.

Compose(S_A,S_B):
  signature를 단순 합치면 A와 B 사이 직교성이 보장되지 않는다.
  global re-orthogonalization은 기존 route를 바꾸고 exact associative Compose를 깬다.
  block-disjoint coordinate를 새로 주면 growing external address ledger가 된다.

Read(query,state):
  query signature가 u_r와 같을 때 row r을 읽는다.
  source/query shared-signature law가 없으면 equality, similarity 또는 all-row scan을 추가해야 한다.

Credit:
  next legal-character loss의 finite difference는 여러 live row의 aggregate effect만 본다.
  row별 intervention target이 없으므로 unique credit을 쓰지 못한다.

LegalOutput:
  선택된 row와 local state를 GLIM-C legal branch distribution에 넣을 수 있다.
  그러나 LegalOutput은 Write/Read 실패를 고치지 않는다.
~~~

## 합성 반례

segment A와 B에서 각각 내부 직교 signature를 찾았다고 하자.

~~~text
A: {u1, u2} orthogonal
B: {v1, v2} orthogonal
~~~

`u1`과 `v1`이 같은 direction일 수 있으므로 union은 직교하지 않는다. B를 회전해 직교화하면 B의
기존 query route가 변한다. A/B에 별도 coordinate block을 주면 Compose는 되지만 segment ID가 주소가 되고,
later cross-segment query는 어느 block을 볼지 다시 찾아야 한다.

따라서 local independent influence는 global stable address와 exact Compose를 동시에 만들지 못한다.

## matched-control 예측

~~~text
TRUE:
  raw GLIM bits + learned influence regularizer

SHUFFLE:
  GLIM bit position을 고정 permutation하고 같은 capacity/ledger를 사용

TOKEN:
  token ID를 fixed binary code로 바꾸고 같은 influence regularizer를 사용
~~~

semantic address가 아니라 code-space orthogonality가 이득의 원인이면 TRUE의 이득은 SHUFFLE/TOKEN에도
남는다. 반대로 GLIM legality가 실제 원인이면 legal character validity·BPC에는 이득이 날 수 있지만,
nonlocal compositional accuracy와 occurrence Read에는 별도 상승이 없다. 현재는 Write/Read mechanism이
닫히지 않아 이 실험을 실행할 단계가 아니다.

## 최종 판정

~~~text
State       = DEFINED_ON_PAPER
Write       = FAIL (counterfactual occurrence intervention unavailable)
Compose     = FAIL (cross-segment orthogonality or stable route lost)
Read        = FAIL (no two-sided source/query signature law)
Credit      = FAIL (aggregate next-bit effect is not row-specific)
LegalOutput = CONDITIONAL_PASS

F1-F14 repetition = NO
natural nonlocal mass = NOT_ESTABLISHED_FOR_ROUTE
matched TRUE/SHUFFLE/TOKEN ownership = NOT_TESTABLE_BEFORE_MECHANISM
READY_FOR_APPROVAL = NO
~~~

판정은 다음과 같다.

~~~text
NEW_IMA_BOUND__ORTHOGONAL_INFLUENCE_REDUCES_CROSSTALK_BUT_GENERAL_GLOBAL_IDENTIFIABILITY_REQUIRES_STRONGER_CONTINUOUS_FIXED_SOURCE_ASSUMPTIONS__DISCRETE_GLIM_BITS_CANNOT_CREATE_OPEN_WORLD_TWO_SIDED_ROUTES__NO_READY_CANDIDATE
~~~

IMA는 source/address가 이미 있을 때 간섭을 줄이는 보조원리로 보존한다. source/address를 raw GLIM bit에서
처음 만드는 핵심 알고리즘으로는 닫는다.

다음 비동형 감사는 fixed source vector를 버리고, variable-cardinality latent set 또는 point-process의
birth/death를 sequential partial emission만으로 식별하는 정리가 있는지 확인한다. known object slot,
supplied thinning/intervention label, exact span ID를 요구하면 즉시 닫고, 통과할 경우에만 dynamic Write/Compose/Read로 환원한다.

## 1차 출처

- Gresele et al., *Independent mechanism analysis, a new concept?*, NeurIPS 2021: https://proceedings.neurips.cc/paper_files/paper/2021/hash/edc27f139c3b4e4bb29d1cdbc45663f9-Abstract.html
- Buchholz et al., *Function Classes for Identifiable Nonlinear Independent Component Analysis*, NeurIPS 2022: https://proceedings.neurips.cc/paper_files/paper/2022/hash/6c5da478b9d13f541993d67897a0bb30-Abstract-Conference.html
- Ghosh et al., *Independent Mechanism Analysis and the Manifold Hypothesis*, arXiv 2023: https://arxiv.org/abs/2312.13438
