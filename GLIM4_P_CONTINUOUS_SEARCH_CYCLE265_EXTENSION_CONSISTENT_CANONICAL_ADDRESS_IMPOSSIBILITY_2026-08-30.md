# GLIM4-P 연속 탐색 Cycle 265 — extension-consistent 정준주소 불가능성

- 날짜: 2026-08-30
- 단계: 문헌·형식·공학 감사
- 실행: 코드 0, 학습 0, CPU/GPU 0
- 종이 후보: `GECA` (`GLIM Extension-Consistent Addresser`)

## 활성 GOAL 카드

~~~text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립 구조를 전처리 장식으로 잃지 않으면서,
  말뭉치의 동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 찾는다.

현재 미해결 병목:
  Cycle264의 관계 description은 현재 graph에서 singleton이면 direct Read가 가능하지만,
  미래에 같은 description의 node가 추가되면 과거 Write 주소가 깨진다.

후보가 병목을 바꾸는 직접 메커니즘:
  매 prefix graph를 canonize해 node에 구조적 label을 주고,
  graph extension 뒤에도 과거 node label을 바꾸지 않는 주소법을 찾는다.

GOAL 직접 판정값:
  외부 ID·position·vector 없이 source occurrence에 쓴 address가 모든 legal extension 뒤 보존되고,
  later query가 같은 address를 재생성해 한 row만 읽는가.

성공 시 달라지는 것:
  retroactive descriptor rename 없이 open-world relation row의 Write/Compose가 닫힌다.

우회 방지:
  graph isomorphism 속도 자체를 목표로 삼지 않는다.
  static whole-graph signature를 occurrence selective Read로 과장하지 않는다.
~~~

## 문헌의 실제 양성

graph canonization은 각 isomorphism class에 하나의 canonical graph representation을 준다. 따라서 두 graph가
같은 구조인지 빠르게 비교하고, 동형 subgraph/pattern을 같은 key로 저장하는 데 유효하다.

Piperno의 Traces 계열은 individualization-refinement search와 automorphism orbit pruning으로 practical
canonization을 크게 줄였다. Katebi, Sakallah, Markov도 symmetry detection이 canonical-label search를 줄이는
원리를 보였다. 이는 **전체 구조의 동일성 key**를 만드는 진짜 양성이다.

그러나 Babai의 graph-isomorphism 개요가 명시하듯 canonical labeling은 엄밀히는 automorphism group에 의한
labeling coset까지만 유일하다. symmetric node 각각의 원래 identity를 구조만으로 고유하게 정하는 것과 다르다.

## canonical form과 point address의 형식적 차이

canonical form은 다음을 만족한다.

~~~text
Canon(G) = Canon(H)  iff  G is isomorphic to H.
~~~

GLIM이 필요한 occurrence address는 더 강하다. graph마다 함수 `a_G:V(G)->A`가 있어야 하고 다음 세 조건이
동시에 필요하다.

~~~text
1. Isomorphism equivariance:
   a_H(phi(v)) = a_G(v) for every isomorphism phi:G->H.

2. Injectivity:
   u != v  =>  a_G(u) != a_G(v).

3. Extension persistence:
   a_H(i(v)) = a_G(v) for every legal extension embedding i:G->H.
~~~

1은 incidental input numbering에 무관한 structural address, 2는 개별 row 선택, 3은 append-only Write 안정성이다.

## 정리 1 — automorphism orbit에서는 고유 point address가 없다

`G`의 automorphism `pi`가 `u`를 다른 node `v`로 옮긴다고 하자. equivariance에 `H=G`, `phi=pi`를 넣으면:

~~~text
a_G(v) = a_G(pi(u)) = a_G(u)
~~~

그러나 injectivity는 `a_G(v) != a_G(u)`를 요구한다. 모순이다.

~~~text
nontrivial automorphism orbit
  => intrinsic canonical point identity is impossible.
~~~

canonizer가 symmetric graph의 canonical adjacency matrix를 하나 고를 수 있다는 사실은 반례가 아니다. 여러
original-to-canonical permutations가 같은 matrix를 만들며, 어느 symmetric original node가 canonical position
`k`인지 구조적으로는 정해지지 않는다.

Albertson과 Collins의 distinguishing-number 결과도 비용을 보여준다. complete graph `K_t`의 모든 symmetry를
깨려면 `t`개의 distinguishing labels가 필요하다. 즉 완전히 교환가능한 occurrence `t`개를 개별화하려면
구조 밖 label 정보가 occurrence 수와 함께 늘어난다.

## 정리 2 — 현재 rigid여도 모든 미래 extension에 안정적일 수 없다

현재 `G`에서 node `u`가 구조적으로 유일해도, 새 node `v`를 `u`의 twin으로 추가할 수 있다. `v`가 기존 node에
대해 `u`와 같은 edge/label relation을 갖게 만들면 확장 graph `H`에는 `u`와 `v`를 바꾸는 automorphism이 생긴다.

~~~text
G: u is currently unique
H = G + a future structural twin v
Aut(H) contains swap(u,v)
~~~

정리 1에 의해 `H`에서 intrinsic injective label은 불가능하다. 따라서 모든 허용 extension에 대해 과거 주소를
보존하는 구조-only labeler는 존재하지 않는다.

가능하려면 미래 extension class가 다음 중 하나를 보장해야 한다.

1. 기존 node의 witness를 새 node가 절대 복제할 수 없다.
2. node마다 immutable unique label/order를 입력으로 준다.
3. 개별 identity 대신 automorphism orbit 전체를 하나의 대상으로 취급한다.

1은 future-closed key constraint, 2는 supplied ID/position, 3은 occurrence별 value 선택을 포기한 predictive
quotient다.

## 정리 3 — history를 보존하려면 permutation 정보를 저장해야 한다

최종 graph가 `n`개의 서로 구별되지 않는 isolated node라고 하자. 이 graph는 어떤 birth order로 만들어도 같은
unlabeled final graph이고 `n!`개의 vertex permutation을 허용한다.

birth 때 붙인 handle과 현재 canonical position의 correspondence를 복구하려면 가능한 `n!` mapping 중 하나를
기록해야 한다.

~~~text
history-specific correspondence lower bound >= log2(n!) bits
~~~

birth order 자체를 graph label로 넣으면 이 하한을 order에 저장한 것이다. 이를 빼면 final graph만으로 어느
node가 먼저 생겼는지 복구할 수 없다.

따라서 dynamic canonization은 identity ledger를 없애지 않고 **permutation/correspondence ledger로 재표현**한다.

## 실제 streaming canonization 논문의 경계

Paredes와 Ribeiro의 `Fast streaming small graph canonization`은 dynamic canonization을 실제로 구현한다.
하지만 계약은 다음과 같다.

~~~text
- vertex 수 n은 고정
- 모든 vertex에 distinct integer label 1..n이 이미 있음
- update는 label pair (x1,x2)를 지정하는 edge toggle
- 각 canonical transition 뒤 original/current order 대응 permutation pi_p를 갱신
~~~

즉 update가 어느 두 node에 작용하는지 입력이 먼저 알려주고, 알고리즘은 canonical representation이 바뀔 때
permutation을 합성해 identity correspondence를 보존한다. 무라벨 semantic occurrence를 탄생시키지 않는다.

공학적으로 automaton은 `n`-vertex graph의 isomorphism class마다 node 하나, 가능한 vertex pair마다 transition
하나를 둔다. 논문도 class 수가 빠르게 증가하므로 small graph에만 적합하다고 명시한다. 이는 일반 말뭉치의
open-world relation state에 쓸 bounded predictive state가 아니다.

## 종이 후보 — GECA

~~~text
이름:
  GECA (GLIM Extension-Consistent Addresser)

State:
  GLIM-C legal state
  + current relation graph G_t
  + Canon(G_t)
  + persistent-handle <-> canonical-node permutation mu_t
  + handle-to-value rows.

Write(address,value):
  새 node를 graph에 넣고 다시 canonize한 뒤 새 handle을 만든다.
  handle이 birth order/position이면 generic supplied ID다.
  handle을 빼면 symmetric node의 원 occurrence를 지정할 수 없다.

Compose(S_A,S_B):
  Canon(G_A), Canon(G_B)만으로 Canon(G_A union G_B)의 old-node correspondence는 정해지지 않는다.
  cross-boundary semantic edges와 embedding maps를 공급하고 mu_A,mu_B를 합쳐야 한다.
  symmetric merge에는 여러 가능한 permutation/hypothesis가 남는다.

Read(query,state):
  query가 persistent handle을 내면 mu_t를 통해 direct Read한다.
  query가 structure만 내면 현재 singleton/orbit까지만 고르며 Cycle264로 돌아간다.

Credit:
  next-choice loss로 relation law를 학습할 수 있어도 observationally symmetric histories는 같은 loss를 낸다.
  loss는 근거 없는 permutation 하나를 정답 identity로 선택하지 못한다.

LegalOutput:
  successful Read score를 GLIM-C legal choice logits에 넣으면 exact normalization 가능하다.
  identity birth 실패를 고치지는 않는다.
~~~

## Compose 반례

`A`와 `B`가 각각 node 하나와 value `x`,`y`를 가진다. 각 singleton graph의 canonical node label은 모두 `1`이다.

~~~text
S_A: canonical node 1 -> x
S_B: canonical node 1 -> y
~~~

union graph가 같은 label의 isolated node 두 개라면 canonical form은 존재하지만, 어느 canonical occurrence가 `x`를
가졌는지는 graph structure에 없다. `Compose`가 둘 중 하나를 선택하면 input numbering/birth order를 쓴 것이고,
둘 다 보존하면 correspondence map 또는 two-way hypothesis를 저장한다.

~~~text
Canon(G_A), Canon(G_B)
  do not determine persistent point identities in Canon(G_A union G_B).
~~~

## 보존되는 성공원리와 닫히는 확대

~~~text
검증된 성공 원리 A:
  canonical form은 동형인 전체 relation structure를 같은 key로 묶는다.

검증된 성공 원리 B:
  address와 value를 분리하고 correspondence permutation을 보존하면 재배열 뒤에도 정확히 읽을 수 있다.

사용하는 GLIM 근본 구조:
  legal occurrence 순서와 C/J/T part provenance를 lossless하게 운반한다.

새로 확정한 한계:
  whole-graph canonical key는 point address가 아니며,
  persistent point identity는 automorphism을 깨는 label 또는 growing correspondence를 요구한다.
~~~

canonization은 이미 발견된 작은 relation pattern의 중복 제거·cache key로는 보존한다. 이를 address birth나
bounded semantic memory로 확대하지 않는다.

## 과거 실패사 환원 감사

| 가까운 계열 | 같은 부분 | Cycle265의 새 경계 | 판정 |
|---|---|---|---|
| Cycle29 lifted orbit | symmetric object를 orbit으로 압축 | orbit key와 개별 point address를 정리로 분리 | orbit은 value identity를 합침 |
| Cycle34 canonical labeled-address | label+copier의 장거리 이득 | canonical label 자체가 구조에서 무상 생성되지 않음 | 재실험 금지 |
| Cycle46 nominal binding | alpha-renaming과 support map | canon transition permutation도 같은 correspondence 비용 | supplied binder 반복 |
| Cycle110 predictive orbit | true symmetry일 때 sharing | symmetry를 깨지 않으면 개별 Read 불가 | type law만 보존 |
| Cycle261 labeled RFS | persistent label/trajectory 필요 | dynamic canon도 label 대신 permutation을 보존 | identity 정보하한 동일 |
| Cycle263 sync/tree code | known address transport | canonical permutation도 known original IDs를 운반 | address birth 아님 |
| Cycle264 singleton description | static structural address | current rigidity도 future twin extension에 깨짐 | persistence 일반기각 |

이번 감사는 orbit storage나 canonical copier를 다시 구현한 것이 아니다. `canonical form의 존재`가 왜
`extension-consistent occurrence address의 존재`를 뜻하지 않는지 형식적으로 닫았다.

## 근본·형식·공학 카드

~~~text
근본 구조:
  GLIM-C는 surface occurrence에 exact sequence provenance와 legal part path를 준다.
  이를 identity로 쓰면 exact position address이며 semantic query route는 별도다.

형식 계약:
  isomorphism-equivariant + injective + extension-persistent point label은
  nontrivial automorphism 또는 future twin extension이 허용되면 존재하지 않는다.
  canonical graph signature만으로 original-node correspondence를 복구할 수 없다.

공학 경로:
  dynamic canonization은 permutation map, graph state, automorphism search를 지불한다.
  exchangeable n-row history mapping은 최악 log2(n!) bits를 요구한다.

generic 부분:
  graph canonization, automorphism detection, dynamic permutation maintenance.

GLIM 고유분:
  legal choice/boundary/part provenance의 exact ordered label.
  이는 TOKEN position으로 모사되며 semantic point identity 소유권은 없음.

미확인 주장:
  natural raw GLIM 관계에 future duplicate를 금지하는 high-mass endogenous key가 있고,
  later query가 그 key를 같은 방식으로 재생성한다는 주장.
~~~

## matched TRUE/SHUFFLE/TOKEN 판정

세 arm에 같은 relation graph, update stream, canonizer, permutation ledger, search budget을 준다.

~~~text
operations가 original vertex ID를 공급:
  TRUE/SHUFFLE/TOKEN 모두 identity 보존 가능.

ID를 제거하고 structure만 공급:
  세 arm 모두 automorphism orbit 안에서 point identity 불가.

GLIM order를 ID로 사용:
  TOKEN character/token position도 같은 persistent order를 가짐.
~~~

TRUE 고유분이 되려면 C/J/T proper-part가 semantic node의 future-closed key를 controls보다 짧게 만들고, later
query에서도 같은 key를 재생성하며, nonlocal `>=0.03 BPC`를 소유해야 한다. 현재 증거는 없다.

## 최종 판정

~~~text
State       = WHOLE_GRAPH_CANON_PASS / POINT_ID_REQUIRES_CORRESPONDENCE_LEDGER
Write       = FAIL_WITHOUT_IMMUTABLE_LABEL_OR_POSITION
Compose     = FAIL_WITHOUT_CROSS_BOUNDARY_MAP_AND_PERMUTATION
Read        = PASS_ONLY_WITH_SUPPLIED_HANDLE_OR_CURRENT_SINGLETON
Credit      = FAIL_TO_BREAK_OBSERVATIONAL_AUTOMORPHISM
LegalOutput = CONDITIONAL_PASS_AFTER_READ

F1-F14 repetition = NO_NEW_RUN
static/dynamic graph canonization = VALID_GENERIC_TOOL
intrinsic persistent occurrence address = IMPOSSIBLE_IN_GENERAL
raw GLIM future-closed semantic key = NOT_ESTABLISHED
READY_FOR_APPROVAL = NO
~~~

판정문:

~~~text
NEW_CANONICAL_POINT_IDENTITY_BOUND__GRAPH_CANONIZATION_GIVES_A_WHOLE_GRAPH_ISOMORPHISM_KEY_NOT_AN_INTRINSIC_ADDRESS_FOR_EACH_ORIGINAL_OCCURRENCE__ANY_NONTRIVIAL_AUTOMORPHISM_FORCES_EQUIVARIANT_NODE_LABELS_TO_COLLIDE__FUTURE_TWIN_EXTENSIONS_DESTROY_CURRENT_RIGIDITY__DYNAMIC_CANONIZATION_PRESERVES_HISTORY_ONLY_BY_SUPPLIED_VERTEX_IDS_AND_A_PERMUTATION_LEDGER__NO_READY_CANDIDATE
~~~

GECA는 raw GLIM predictor 후보로 닫는다. 코드·학습·CPU·GPU를 열지 않는다.

## 다음 비동형 감사

structure-only persistent identity가 일반적으로 불가능하므로, 다음에는 **현재 singleton**이 아니라 데이터 법칙이
미래 duplicate를 금지하는 `future-closed relational key`가 자연 말뭉치에 존재할 수 있는지 감사한다.

~~~text
다음 질문:
  schema-level functional dependency/key constraint K가 있어
  source occurrence의 composite K가 모든 legal future insertion에서도 unique하고,
  later raw query가 같은 K를 causal하게 재생성하는가.

통과조건:
  - supplied entity ID, exact source position, full literal name이 아님
  - graph/parser annotation 없이 raw GLIM 양쪽에서 계산됨
  - current sample uniqueness가 아니라 future-valid constraint임
  - key discovery/violation/exception/ledger 총비용을 셈
  - TRUE가 matched TOKEN/SHUFFLE보다 짧거나 정확한 key law를 소유함
~~~

이 조건이 성립하면 Cycle264 descriptor의 persistence 문제를 실제로 바꾼다. 성립하지 않으면 composite key도
current distinguishing description 또는 supplied schema로 환원된다.

## 1차 출처

- Babai, *Automorphism Groups, Isomorphism, Reconstruction*: https://people.cs.uchicago.edu/~laci/papers/hbk94.pdf
- Piperno, *Search Space Contraction in Canonical Labeling of Graphs*: https://arxiv.org/abs/0804.4881
- Katebi, Sakallah, Markov, *Graph Symmetry Detection and Canonical Labeling: Differences and Synergies*: https://arxiv.org/abs/1208.6271
- Paredes and Ribeiro, *Fast Streaming Small Graph Canonization*: https://www.dcc.fc.up.pt/~pribeiro/pubs/pdf/paredes-complenet2018.pdf
- Albertson and Collins, *Symmetry Breaking in Graphs*: https://doi.org/10.37236/1242

## 내부 근거

- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_01_최종판정.md`
- `GLIM3_704_706_근본공학감사.md`
- `GLIM4_EFFICIENCY_GOAL_COMPLETION_AUDIT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE29_LIFTED_ORBIT_RELATIONAL_STATE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE34_INCREMENTAL_OWNERSHIP_REAUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE46_NOMINAL_BINDING_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE110_PREDICTIVE_SYMMETRY_SAMPLE_COMPLEXITY_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE261_VARIABLE_CARDINALITY_SET_ORIGIN_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE263_SYNC_TREE_CODE_NO_FREE_ANCESTRY_CERTIFICATE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE264_SINGLETON_DESCRIPTION_OPEN_WORLD_PERSISTENCE_BOUND_2026-08-30.md`
