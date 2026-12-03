# GLIM4-P 연속탐색 Cycle 258 — 관측그룹 식별정리와 open-world 주소 rank 경계

작성일: 2026-08-30  
판정: NEW_GROUPING_IDENTIFIABILITY_BOUND__DISTINCT_CROSS_GROUP_NEIGHBOR_SIGNATURES_IDENTIFY_FIXED_LATENT_COMPONENTS_ONLY_WITH_KNOWN_UNCONTAMINATED_INVERTIBLE_GROUPS_AND_FULL_ROW_RANK__RAW_TEXT_OPEN_WORLD_OCCURRENCES_VIOLATE_THE_CONTRACT__NO_READY_CANDIDATE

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
  multi-site co-edit는 비문자열동일 dependency의 자연질량을 보여 주지만,
  anchor·fact graph 없이 latent relation factor와 deployment occurrence route를 식별하지 못한다.

이번 질문:
  semantic label·intervention·paired revision 없이,
  관측변수의 grouping만으로 partial observation의 latent component와 occurrence 주소를 식별할 수 있는가.

직접 측정값:
  known entity/schema 없이 raw GLIM observation group에서
  같은 type의 여러 live occurrence가 서로 다른 Write/Read row로 식별되는가.

범위 이탈 방지:
  causal representation benchmark나 image disentanglement를 목표로 바꾸지 않는다.
  grouping 정리는 GLIM-P의 주소 생성과 선택 읽기 계약으로만 평가한다.
~~~

## G-CaRL 정리가 실제로 보장하는 것

Morioka와 Hyvärinen의 ICML 2024 G-CaRL은 intervention·temporal supervision 없이
관측 grouping으로 latent causal variables를 식별하는 강한 양성이다.

관측과 latent가 미리 M개 비중첩 group으로 나뉘고 다음이 성립한다.

~~~text
x = [x^1,...,x^M]
s = [s^1,...,s^M]
x^m = f^m(s^m)
~~~

즉 관측 group m은 자기 latent group m만 보고 다른 latent group의 관측혼입은 없다.
각 f^m은 기본 정리에서 invertible C2 diffeomorphism이며 latent와 관측 group 차원이 같다.

latent joint density는 group 내부 potential과 group 사이 pairwise potential로 분해된다.
각 latent variable은 다른 group에 neighbor를 가져야 하고, 각 group의 양방향 inter-group
adjacency row를 모은 행렬이 all-zero row 제거 후 full row-rank여야 한다.
causal potential의 cross-derivative에도 nonfactorizable·asymmetric 조건이 붙는다.

학습은 같은 sample의 group tuple과 group별로 sample index를 따로 섞은 tuple을 분류한다.

~~~text
positive:
  [x^1(n), x^2(n), ..., x^M(n)]

negative:
  [x^1(n1*), x^2(n2*), ..., x^M(nM*)]
~~~

group-wise shuffling이 inter-group dependency를 끊으므로, universal nonlinear regression이
이를 구별하려면 각 group mixing의 inverse를 배워야 한다. 무한표본·전역최적 조건에서 latent는
group 안의 permutation과 variable-wise invertible transform까지 식별된다.

## 새로 보존할 성공 원리

이 정리의 핵심은 grouping이라는 이름보다 다음 조건이다.

> 고정 latent coordinate마다 cross-group neighbor의 종류와 세기가 달라 adjacency row가
> full row-rank이면, 그 interaction signature가 coordinate permutation을 깬다.

이는 Cycle255의 distinct binary interaction signature를 passive continuous dependency로 일반화한다.
외부가 interaction target을 직접 표시하지 않아도 여러 group 사이의 차등 연결이 충분하면
fixed latent type을 식별할 수 있다.

따라서 다음 성공 원리는 보존한다.

~~~text
관측 보존:
  같은 sample의 group 결합을 버리지 않는다.

주소-내용 분리:
  latent coordinate는 cross-group neighbor signature로 식별하고 값은 별도로 보존한다.

선택 읽기:
  query group의 signature가 맞는 fixed coordinate interaction만 읽는다.

공학 가능성:
  sparse adjacency signature이면 dense all-pair memory보다 작을 수 있다.
~~~

## open-world occurrence에 대한 rank 반례

group m 안의 두 live occurrence i,j가 같은 relation type과 같은 공유법칙을 갖고,
아직 occurrence-specific ID나 neighbor가 없다고 하자. 그러면 다른 group과의 adjacency signature가 같다.

~~~text
Lbar_m[i,:] = Lbar_m[j,:]
~~~

동일한 두 행이 있으므로 Lbar_m은 full row-rank일 수 없다.
두 occurrence를 맞바꿔도 관측분포와 group-shuffle objective가 변하지 않는다.

~~~text
(row_i, value_i) <-> (row_j, value_j)
~~~

정리의 A1을 회복하려면 둘을 구별하는 occurrence-specific neighbor, source ID, 위치, literal content,
또는 이미 연결된 relation edge가 필요하다. 이것들이 바로 아직 만들지 못한 ledger address다.

즉 G-CaRL은 type coordinate가 distinctive connectivity를 이미 가질 때 그 좌표를 식별한다.
동일 type의 새 occurrence에 distinctive connectivity를 처음 쓰는 Write를 만들어 주지는 않는다.

## raw GLIM에 가능한 grouping 세 가지

### 1. 초성·중성·종성 또는 bit phase grouping

group boundary는 canonical GLIM이 직접 준다. 그러나 각 부분은 별개의 semantic latent group만의
가역 관측이 아니다. 한 음절의 C/J/T는 같은 문자·단어·문맥에 공동 의존하며 legal syllable constraint로
서로 강하게 결합된다.

group shuffle은 자모 결합가능성, 음운·형태 및 local legality를 배울 수 있다.
그러나 fixed local form class이고 arbitrary entity/relation occurrence 주소가 아니다.
이는 Cycle103 self-supervision, Cycle234 C/J/T three-view, Cycle252 local form bias 계열이다.

### 2. 위치·문장·span grouping

문자위치나 문장경계는 raw stream에서 보이지만 한 span은 subject, object, tense, discourse,
lexical identity 등 여러 latent variable의 many-to-one 방출이다. 언급되지 않은 live row는
해당 span의 어느 관측부분도 생성하지 않는다.

time index를 group으로 쓰는 G-CaRL 예시는 같은 time-varying mixing을 가진 시계열 realization을
여러 번 관측하는 계약이다. 서로 다른 자연문서의 7번째 span은 같은 latent coordinate가 아니다.
가변 길이와 새 occurrence 생성도 fixed-dimensional group model을 깨뜨린다.

### 3. source·query·future value grouping

GOAL에는 가장 가깝고 aligned tuple이 있다면 dependency law를 배울 수 있다.
그러나 어떤 source·query·value가 한 relation sample인지 먼저 묶어야 한다.
parser/schema는 supplied relation이고, literal match는 exact ledger이며, all-pair 후보는 큰 장부다.

이는 Cycle234/236의 three-view alignment 경계와 동일하다.

## partial observation은 정리의 약한 버전이 아니다

G-CaRL sample은 모든 group을 같은 n에서 함께 관측한다. 반면 raw next-character stream은
한 시점에 전체 live semantic state의 일부 표현만 방출한다.

~~~text
G-CaRL:
  x(n) = [f1(s1(n)), ..., fM(sM(n))]
  모든 group이 sample n에서 동시에 관측됨.

raw text:
  y_t ~ p(. | live rows, local form)
  일부 row만 간접 영향하고 많은 row는 전혀 방출되지 않음.
~~~

missing group을 0이나 unknown symbol로 채우면 absence와 latent value를 구분하는
별도 observation model이 필요하다. whole history를 한 sample로 잡으면 group dimension과
occurrence 수가 corpus와 함께 자라고, learner가 압축하려던 ledger를 입력에 다시 넣게 된다.

따라서 full group tuple에서 증명된 식별성을 partial autoregressive emission으로 옮길 수 없다.

## 연속 vector 정리를 bit table로 바꿀 때 사라지는 보장

원 정리는 continuous latent·observation, C2 diffeomorphism, cross-derivative,
universal nonlinear feature extractor를 쓴다. 구현도 group feature vector와 pairwise nonlinear score다.

GLIM bit에서 discrete contrastive count를 쓰는 것은 가능하다. 그러나 그 순간 원 정리의
diffeomorphism·derivative identifiability 증명은 적용되지 않는다. finite discrete 대안은 다음으로 환원된다.

~~~text
fixed small group:
  contingency table / pairwise Markov random field / finite latent class

large open-world group:
  sparse graph ledger + residual + route index

source-query-value aligned group:
  supplied three-view relation event
~~~

따라서 vector를 bit table로 표기만 바꿔 G-CaRL 보장을 가져오는 것은 금지한다.

## 종이 후보 — GLIM Group-Contrastive Address Ledger

~~~text
이름:
  GGCAL (GLIM Group-Contrastive Address Ledger)

State:
  canonical raw-GLIM group state
  + sparse cross-group interaction signatures
  + individual value/residual ledger
  + GLIM-C legal state.

Write(address,value):
  same-sample group tuple와 independently shuffled tuple의 차이를 누적해
  distinct neighbor signature를 가진 fixed coordinate에 value를 쓴다.
  signature가 중복되는 new occurrence의 address는 정의되지 않는다.

Compose(S_A,S_B):
  raw sufficient statistics는 합산 가능하다.
  fitted inverse와 adjacency coordinate는 global refit·permutation alignment 없이 exact 합성되지 않는다.
  segment B에서 새 occurrence가 생기면 fixed dimension도 변한다.

Read(query,state):
  current group signature가 fixed coordinate의 pairwise factor를 선택한다.
  같은 signature의 여러 occurrence 중 특정 value row는 고르지 못한다.

Credit:
  aligned-vs-group-shuffled contrastive loss + ordinary next-bit NLL.
  fixed group dependency에는 credit가 가지만 occurrence-specific Write에는 target-before 신호가 없다.

LegalOutput:
  선택된 factor score를 GLIM-C legal branches에 넣고 합법문자 전체 확률합 1을 보장한다.
~~~

## 후보 환원·폐쇄 감사

| 구성 | 가까운 과거 계열 | 같은 실패 원인 |
|---|---|---|
| C/J/T group shuffle | Cycle103/234/252 | local form·finite type, nonlocal row 없음 |
| time/span group | HMM/WFA/context factor | fixed position 또는 many-to-one emission |
| source/query/value group | Cycle234/236 | relation tuple alignment가 먼저 필요 |
| sparse adjacency signature | Cycle209 graph ledger / Cycle255 GBISL | row response·neighbor가 주소보다 먼저 필요 |
| group feature inverse | nonlinear ICA/vector CRL | GLIM bit가 dense latent 전처리로 소실 |
| discrete pairwise table | finite MRF/count ledger | state·edge 수 성장, instance route 없음 |

GGCAL은 passive cross-group signature라는 양성 원리를 정확히 보존하지만,
raw text 계약에서는 State가 fixed-dimensional이지 않고 Write·Compose·Read가 닫히지 않는다.
따라서 구현·factor 수·group 폭·contrastive loss 튜닝은 열지 않는다.

## 근본·형식·공학 카드

~~~text
글림 근본 구조:
  C/J/T와 legal phase는 관측 group boundary를 무손실·상수규칙으로 제공한다.
  그러나 이 group은 orthographic local structure이지 semantic occurrence ownership이 아니다.

형식 계약:
  full-row-rank neighbor signature는 fixed coordinate를 global permutation까지 식별할 수 있다.
  duplicate same-type occurrence row는 rank를 깨고, partial many-to-one emission은 invertibility를 깨며,
  새 occurrence는 fixed-dimensional state를 깨뜨린다.

공학 경로:
  sparse full-rank signature가 실제 주어지면 bitset adjacency와 direct index가 가능하다.
  signature를 찾기 위해 모든 span pair를 비교하면 O(K)~O(K^2) scan과 growing graph ledger가 돌아온다.
  continuous inverse learner는 dense vector compute이고 discrete table은 alphabet·edge 수만큼 커진다.

generic 부분:
  nonlinear ICA, causal representation learning, noise-contrastive group shuffling,
  pairwise Markov random field, graph factorization.

GLIM 고유분:
  canonical proper-part group이 OOV source와 query 양쪽에서 같은 sparse interaction row를
  TOKEN/SHUFFLE보다 짧게 재생성하는 부분.
  현재 양성은 local legality·morphology뿐이고 open-world occurrence에는 없다.

미확인:
  raw GLIM 관측 support의 구조적 희소성이 known group 없이 semantic component를 식별하고,
  같은 type의 새 occurrence마다 distinctive route를 만드는가.
~~~

## matched TRUE/SHUFFLE/TOKEN 사전관문

향후 group 기반 후보를 다시 열려면 세 arm에 같은 group boundary 정보, group 수,
latent coordinate 수, pairwise edge budget, contrastive negatives, route/index/residual storage를 준다.

~~~text
ordinary held-out raw LM:
  group classification이 아니라 일반 next-bit BPC에서 측정

selective nonlocal mass:
  >= 5%

TRUE - best control:
  >= 0.03 BPC

occurrence test:
  같은 type의 둘 이상 live row를 swap해도 query가 올바른 value를 골라야 함

rank audit:
  TRUE에서만 occurrence neighbor signatures가 full row-rank가 되는 자연근거

total cost:
  group encoder + contrastive search + adjacency + route + residual + LegalOutput 포함
~~~

현재는 fixed type 식별 원리만 있고 open-world occurrence Write가 없으므로 실행문턱 이전이다.

## 판정

~~~text
맞음:
  known uncontaminated observation groups와 distinctive full-row-rank neighbor signatures가 있으면
  passive data만으로 fixed latent components를 식별할 수 있다.
  이는 learner + sparse interaction ledger에 유용한 성공 원리다.

틀림:
  raw text의 C/J/T·span grouping이 semantic latent group의 invertible exclusive observation이다.
  group shuffle가 새 occurrence의 address와 value binding을 만든다.
  continuous vector identifiability 정리를 discrete bit table에 그대로 적용할 수 있다.

미확인:
  known grouping을 제거하고도 raw GLIM bit의 observation-support sparsity가
  latent component와 deployment source-query route를 함께 식별하는가.
~~~

판정은
NEW_GROUPING_IDENTIFIABILITY_BOUND__DISTINCT_CROSS_GROUP_NEIGHBOR_SIGNATURES_IDENTIFY_FIXED_LATENT_COMPONENTS_ONLY_WITH_KNOWN_UNCONTAMINATED_INVERTIBLE_GROUPS_AND_FULL_ROW_RANK__RAW_TEXT_OPEN_WORLD_OCCURRENCES_VIOLATE_THE_CONTRACT__NO_READY_CANDIDATE
다. 코드·자료다운로드·CPU·GPU는 열지 않는다.

## 다음 비동형 조건

known group partition 계열은 닫는다. 다음에는 group을 먼저 주지 않고,
observation-to-latent mixing의 sparse support 자체로 component가 식별되는
structural-sparsity nonlinear ICA 이론을 감사한다.

~~~text
다음 질문:
  raw GLIM proper-part가 관측 Jacobian/support의 실제 희소구조를 제공해
  group·intervention·paired view 없이 latent component를 식별하는가.

통과조건:
  1. support/group을 사전에 공급하지 않는다.
  2. discrete GLIM emission에서도 식별 증명이 남는다.
  3. fixed latent type뿐 아니라 new occurrence Write를 정의한다.
  4. partial autoregressive observation에서 Compose와 Read가 닫힌다.
  5. sparsity가 TOKEN/SHUFFLE에도 동일하게 존재하지 않는다.
~~~

후보 문헌은 nonlinear ICA의 structural sparsity 및 그 일반화 정리로 제한한다.
단순 sparse neural network, pruning, sparse attention은 주소 식별정리가 아니므로 제외한다.

## 1차 근거

- Morioka & Hyvärinen, ICML 2024:
  https://proceedings.mlr.press/v235/morioka24a.html
- arXiv HTML full text:
  https://arxiv.org/html/2310.15709

