# GLIM4-P 연속탐색 Cycle 259 — 구조희소성 source 식별과 표면글자 shortcut 경계

작성일: 2026-08-30  
판정: NEW_STRUCTURAL_SPARSITY_BOUND__UNSUPERVISED_SUPPORT_MINIMIZATION_IDENTIFIES_FIXED_SOURCES_ONLY_WITH_PARENT_INTERSECTION_WITNESSES__RAW_GLIM_BITS_PREFER_SURFACE_SYMBOL_CAUSES_AND_DO_NOT_CREATE_TWO_SIDED_OPEN_WORLD_ROUTES__NO_READY_CANDIDATE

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
  known observation grouping과 distinctive cross-group rank는 fixed latent type을 식별하지만,
  open-world same-type occurrence의 고유 neighbor/address를 먼저 가정한다.

이번 질문:
  known group 없이 observation-to-latent mixing의 sparse support만으로
  semantic component와 new occurrence Write/Read route를 식별할 수 있는가.

직접 측정값:
  raw GLIM proper-part에서 학습된 최소 support가 surface symbol이 아니라
  동적 relation occurrence를 고립시키고 later query에서도 같은 route를 재생성하는가.

범위 이탈 방지:
  image disentanglement나 sparse neural network 효율을 목표로 바꾸지 않는다.
  구조희소성은 GLIM-P의 주소 생성·보존·선택 읽기 계약으로만 평가한다.
~~~

## 구조희소성 정리의 정확한 양성

Zheng, Ng, Zhang의 NeurIPS 2022 결과는 auxiliary label 없이 nonlinear ICA source를 식별한다.

~~~text
latent source:
  s = (s1,...,sn), marginally independent

observation:
  x = f(s)

mixing support:
  F = support(J_f(s))
~~~

핵심 Structural Sparsity 조건은 모든 source k에 대해 observed coordinate 집합 C_k가 존재하여
그 coordinate들의 parent-support 교집합이 정확히 k 하나가 되는 것이다.

~~~text
intersection over i in C_k of F[i,:] = {k}
~~~

중요한 점은 coordinate 하나가 k만의 sole child일 필요는 없다는 것이다.
여러 observed coordinate가 각각 여러 source를 보더라도, 그 parent 집합들의 교집합이
k 하나로 떨어지면 된다.

추정기는 true distribution을 맞추는 후보 중 mixing Jacobian support의 L0 크기가
true support보다 커지지 않도록 제한한다. smooth invertible mixing, Jacobian span의
generic condition과 structural sparsity가 맞으면 source는 component-wise invertible transform과
permutation까지 식별된다. 즉 anchor 위치를 입력으로 주지 않고 최소 support 해로 찾을 수 있다.

## 2023 확장이 없앤 것과 남긴 것

Zheng와 Zhang의 NeurIPS 2023 결과는 observed dimension이 source보다 큰 undercomplete case에서도
같은 parent-intersection 조건으로 full identifiability를 보였다. 일부 source만 sparsity·independence를
만족하는 경우에는 그 subset만 component-wise 식별할 수 있다.

dependent source subset은 auxiliary variable u의 충분한 변화가 있으면 subspace-wise 식별할 수 있고,
irreducible independent group 구조에서도 group-wise 식별 결과를 준다.

따라서 다음 반론은 틀렸다.

~~~text
관측수가 source보다 많아서 적용 불가:
  2023 undercomplete 정리가 해결한다.

일부 source가 dependent라서 전부 무효:
  sparse independent subset은 부분 식별할 수 있다.
~~~

그러나 다음은 그대로 남는다.

~~~text
fixed-dimensional source vector
large repeated sample
smooth continuous mixing/Jacobian
source별 parent-intersection witness
dependent subset에는 auxiliary variation 또는 subspace ambiguity
~~~

## 새로 보존할 성공 원리

이번 문헌에서 보존할 양성은 다음이다.

> 여러 관측의 causal parent-support 교집합이 한 source만 남기고,
> 그 구조가 가장 희소한 정확모형이라면 source coordinate를 외부 anchor label 없이 찾을 수 있다.

이는 Cycle217의 one-sided exclusive witness를 학습 가능한 support-minimization 조건으로 강화한다.
학습기 + 장부 구조에 대입하면 원리상 다음 역할분리가 가능하다.

~~~text
learner:
  repeated observations에서 sparse parent support와 shared source law를 찾는다.

ledger:
  식별된 source coordinate의 현재 value와 예외만 보존한다.

reader:
  query observation의 support intersection이 같은 source coordinate를 고르면 direct Read한다.
~~~

단, 마지막 reader 조건은 원 nonlinear ICA 정리가 보장하지 않는다.

## GLIM의 결정적 surface-symbol shortcut

한 글자 W의 GLIM bit를 X_1,...,X_B라 하자.

~~~text
X_b = GLIM_CODE_b(W)
~~~

canonical legal compiler 때문에 모든 bit는 surface symbol W에서 결정론적으로 생성된다.
latent graph에 W를 포함하면 각 bit parent set의 공통원인은 W다.

~~~text
intersection over b of Parents(X_b) contains W
~~~

적절한 bit subset에서는 교집합이 W 하나로 떨어진다. 그러면 structural sparsity가 가장 쉽게 식별하는
source는 entity, event, relation이 아니라 whole-character 또는 local-form identity다.

semantic relation Z는 보통 다음처럼 W의 upstream 원인 중 하나다.

~~~text
Z + syntax + discourse + lexical choice -> W -> GLIM bits
~~~

관측 bit의 direct sparse parent는 W이고 Z는 syntax·discourse와 함께 W에 섞인다.
정확 likelihood와 최소 support만 최적화하면 W latent가 semantic Z보다 더 짧고 직접적인 설명이다.

이 surface solution은 TOKEN arm에도 그대로 있다. TOKEN ID에서 fixed compiler로 GLIM bits를 복원하면
동일한 W shortcut을 얻는다. 따라서 bit decomposition이 보존돼도 semantic ownership은 생기지 않는다.

## open-world occurrence가 ICA sample과 맞지 않는 이유

ICA에서 source coordinate k는 모든 sample에 같은 종류의 고정좌표다.
반면 자연문서의 occurrence는 sample마다 수와 identity가 바뀐다.

~~~text
document 1:
  occurrences = {a,b,c}

document 2:
  occurrences = {d,e}
~~~

고정 coordinate로 놓으면 다음 셋 중 하나다.

1. coordinate가 relation type이면 occurrence value·순서를 합쳐 selective Read를 못 한다.
2. coordinate가 전세계 entity/fact ID이면 거대 exact ledger/schema가 된다.
3. coordinate가 document-local slot이면 sample 사이 permutation과 variable cardinality가 남는다.

한 긴 문서를 한 sample로 두면 source를 식별할 반복표본이 없다.
sliding window를 sample로 두면 fixed local state/HMM·predictive quotient가 되고,
개별 장거리 occurrence는 window마다 다른 좌표로 사라진다.

따라서 undercomplete extension도 observed coordinate 수만 늘릴 뿐,
새 occurrence의 birth·death와 address binding을 정의하지 않는다.

## one-sided parent intersection과 two-sided route의 차이

structural sparsity는 source를 생성관측에서 식별하는 one-sided 조건이다.

~~~text
source occurrence z
  -> observed set C_z
  -> parent intersection {z}
~~~

GLIM-P에는 later query 쪽에서도 같은 row가 필요하다.

~~~text
source observations C_z -> Write(route_z,value)
query observations  Q_z -> Read(route_z)
same route before target
~~~

원 정리는 Q_z의 존재, C_z와 Q_z의 match law, 자연 비국소 mass를 보장하지 않는다.
C_z만 있으면 source type representation은 배울 수 있지만 later query relevance는
별도 parser, similarity, exact identity 또는 all-pair search를 요구한다.

즉 Cycle217의 two-sided exclusive anchor 필요조건을 우회하지 않는다.

## discrete GLIM support로 옮길 때의 증명 손실

원 정리는 smooth continuous mixing의 Jacobian support와 span variation을 사용한다.
GLIM bit는 finite discrete observation이므로 derivative가 없다.

Boolean discrete derivative나 intervention influence를 정의할 수는 있다.

~~~text
D_k X_b = X_b(s_k=1) XOR X_b(s_k=0)
~~~

그러나 latent s_k를 실제로 flip한 counterfactual observation이 raw corpus에 없으므로
이 support를 직접 관측할 수 없다. passive finite distribution의 여러 Boolean factorization은
같은 likelihood와 같은 support 크기를 가질 수 있다.

continuous encoder를 붙여 Jacobian을 쓰면 GLIM bit는 dense vector mixing의 입력 전처리로 소실된다.
discrete factor table을 쓰면 latent incidence와 factor value를 저장하는 graph/Boolean ledger가 된다.

따라서 Jacobian의 이름만 bit influence로 바꿔 identifiability theorem을 가져올 수 없다.

## 종이 후보 — GLIM Sparse Parent-Intersection Ledger

~~~text
이름:
  GSPIL (GLIM Sparse Parent-Intersection Ledger)

State:
  raw GLIM observation sites
  + 최소 parent-support factor hypotheses
  + source별 value/residual ledger
  + GLIM-C legal state.

Write(address,value):
  여러 observed site의 parent-support 교집합이 singleton k가 되면
  k를 source route로 만들고 value를 ledger에 쓴다.
  passive discrete text에서는 parent support 자체와 occurrence coordinate가 미관측이다.

Compose(S_A,S_B):
  raw support evidence count는 합산 가능하다.
  최소 latent factorization과 coordinate permutation은 global refit 없이 exact 합성되지 않는다.
  B에서 새 occurrence가 생기면 source dimension도 변한다.

Read(query,state):
  query site support의 교집합이 같은 singleton k를 만들면 그 row만 읽는다.
  source-side singleton과 query-side singleton의 동일성은 별도 match law가 필요하다.

Credit:
  ordinary next-bit NLL + support/model bits + route/residual bits.
  likelihood가 같은 surface W 해와 semantic Z 해 중 더 희소한 W를 우선한다.

LegalOutput:
  선택된 row와 local GLIM state를 legal branch 분포에 넣고 합법문자 전체 확률합 1을 보장한다.
~~~

## 합성 반례

segment A와 B가 각각 내부 최소 factorization을 갖더라도 latent label이 독립 permutation될 수 있다.

~~~text
S(A):
  factor 1 = occurrence a

S(B):
  factor 1 = occurrence b
~~~

local state만으로 두 factor 1이 같은 source인지 다른 source인지 알 수 없다.
union 뒤 global minimum-support 해가 local minima의 단순 합과 다를 수 있으므로

~~~text
S(A ++ B) != Compose(S(A),S(B))
~~~

가 일반적이다. exact Compose를 위해 literal identity나 cross-segment relation edge를 보존하면
route ledger가 먼저 필요하다.

## 과거 실패사 환원 감사

| GSPIL 구성 | 가까운 계열 | 같은 실패 원인 |
|---|---|---|
| singleton parent intersection | Cycle217 one-sided exclusive anchor | later query witness 없음 |
| multiple observed views | Cycle218/234 multi-view·three-view | aligned source observations 필요 |
| minimum sparse Boolean factor | Cycle223/246 factorization·group testing | address 후 압축, route birth 아님 |
| bit-site incidence graph | Cycle209/231 graph·context bitmap ledger | edge와 후보 search 성장 |
| fixed latent source type | Cycle176/228 finite relation type | occurrence value·identity 없음 |
| continuous Jacobian learner | vector nonlinear ICA | GLIM bit가 preprocessing으로 소실 |
| whole-symbol common parent | TOKEN+compiler / local form state | semantic relation 대신 surface identity |

GSPIL의 parent-intersection 학습 원리는 새롭지만 GLIM raw contract에서는
surface shortcut, discrete support 비식별, variable-cardinality occurrence, two-sided Read 공백 때문에 닫힌다.

## 근본·형식·공학 카드

~~~text
글림 근본 구조:
  canonical GLIM은 surface W를 C/J/T bit와 legal path로 무손실 분해한다.
  이 때문에 local proper-part 공유는 가능하지만 W 자체가 모든 bit의 가장 직접적인 공통원인이다.
  semantic parent-support를 자동 제공하지 않는다.

형식 계약:
  continuous fixed-source 모델에서는 singleton parent intersection + minimal support가 식별성을 준다.
  discrete passive observation, changing source cardinality, cross-segment permutation에서는 증명이 없다.
  source-side 식별만으로 query-side inverse route와 exact Compose가 생기지 않는다.

공학 경로:
  true support가 sparse하고 known route가 생긴 뒤에는 incidence bitset과 inverted index가 가능하다.
  support 발견을 모든 factor·site 조합에서 하면 combinatorial search이고,
  N observation x K source incidence와 residual은 큰 graph ledger가 된다.
  practical L1 Jacobian regularization은 dense differentiable model 계산을 요구한다.

generic 부분:
  nonlinear ICA, sparse factorization, minimum-support causal model,
  Boolean matrix factorization, graph incidence indexing.

GLIM 고유분:
  proper-part observation 집합이 unseen form에서도 같은 semantic source intersection과
  later query route를 TOKEN/SHUFFLE보다 짧게 만드는 부분.
  현재 검증된 intersection은 surface identity와 local morphology뿐이다.

미확인:
  raw natural text에서 surface W를 제외하고도 dynamic relation occurrence마다
  source·query 양쪽에 singleton parent intersection이 존재하는가.
~~~

## matched TRUE/SHUFFLE/TOKEN 사전관문

향후 parent-intersection 후보를 다시 열려면 세 arm에 같은 observation sites,
latent source budget, support edge budget, factor search, route/index/residual storage를 준다.

~~~text
surface-shortcut ablation:
  whole-symbol W와 literal identity만으로 설명되는 factor를 제거한 뒤 평가

two-sided route:
  source와 later query가 target 전에 같은 singleton route를 독립 계산

selective nonlocal mass:
  >= 5%

TRUE - best control:
  >= 0.03 BPC

occurrence swap:
  같은 type의 live rows를 바꿔도 correct value를 선택

total cost:
  support discovery + factor model + incidence + route + residual + LegalOutput 포함
~~~

현재 이 조건을 만족하는 자연 GLIM witness가 없으므로 실행문턱 이전이다.

## 판정

~~~text
맞음:
  sparse parent-support의 교집합이 source 하나를 고립시키면,
  anchor 위치를 미리 주지 않아도 minimum-support learner가 fixed source를 식별할 수 있다.
  undercomplete extension은 source보다 많은 관측을 활용할 수 있어 learner+ledger 방향에 유용하다.

틀림:
  raw GLIM bit의 가장 희소한 공통원인이 자동으로 semantic relation이다.
  fixed-source nonlinear ICA가 variable-cardinality occurrence address를 만든다.
  one-sided source identification이 later query의 same-row Read를 보장한다.
  continuous Jacobian 정리를 discrete bit support에 그대로 적용할 수 있다.

미확인:
  surface-symbol shortcut을 제거한 뒤에도 raw GLIM proper-part가
  two-sided semantic occurrence intersection을 고질량으로 제공하는가.
~~~

판정은
NEW_STRUCTURAL_SPARSITY_BOUND__UNSUPERVISED_SUPPORT_MINIMIZATION_IDENTIFIES_FIXED_SOURCES_ONLY_WITH_PARENT_INTERSECTION_WITNESSES__RAW_GLIM_BITS_PREFER_SURFACE_SYMBOL_CAUSES_AND_DO_NOT_CREATE_TWO_SIDED_OPEN_WORLD_ROUTES__NO_READY_CANDIDATE
다. 코드·자료다운로드·CPU·GPU는 열지 않는다.

## 다음 비동형 조건

structural-support sparsity 계열은 two-sided natural witness가 나오기 전까지 닫는다.
다음에는 support가 dense해도 source별 영향 방향이 서로 독립·직교하면 식별되는
Independent Mechanism Analysis/independent influences 계열을 감사한다.

~~~text
다음 질문:
  sparse/exclusive observed coordinate 없이도
  source별 influence law의 독립성이 component와 occurrence route를 식별하는가.

통과조건:
  1. full identifiability theorem이 실제 존재한다.
  2. fixed smooth vector Jacobian이 아닌 discrete GLIM influence로 정의된다.
  3. surface-symbol influence보다 semantic relation influence를 고른다.
  4. variable-cardinality occurrence와 exact Compose를 다룬다.
  5. source/query 양쪽에서 같은 influence signature를 재생성한다.
~~~

2022 원 논문은 independent influences와 IMA가 경험적으로 유용하다고만 했고,
독립 영향만으로 full identifiability는 아직 증명하지 않았다고 명시했다.
따라서 다음 주기는 후속 이론에서 이 공백이 닫혔는지만 먼저 확인한다.

## 1차 근거

- Zheng, Ng, Zhang, NeurIPS 2022:
  https://proceedings.neurips.cc/paper_files/paper/2022/hash/6801fa3fd290229efc490ee0cf1c5687-Abstract.html
- full text:
  https://arxiv.org/html/2206.07751
- Zheng, Zhang, NeurIPS 2023:
  https://proceedings.neurips.cc/paper_files/paper/2023/hash/2aebc17b683792a17dd4a24fcb038ba6-Abstract-Conference.html

