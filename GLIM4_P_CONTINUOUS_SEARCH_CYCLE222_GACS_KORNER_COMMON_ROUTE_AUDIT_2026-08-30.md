# GLIM4-P 연속탐색 Cycle 222 — Gács-Körner 결정적 common route 감사

날짜: 2026-08-30  
판정: `NEW_EXACT_ROUTE_BOUND__DETERMINISTIC_SHARED_KEY_IS_SUPPORT_COMPONENT__PAIRING_AND_NOISE_REMAIN_BLOCKERS`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 새 질문

Cycle217의 source-side `A`와 query-side `B`가 외부 schema·embedding 없이 같은 이산주소를 계산하는
최대 조건을 정보이론으로 고정한다.

source observable을 `X`, later query observable을 `Q`라 하자. 두 쪽이 서로의 값을 보지 않고도

```text
K = f(X) = g(Q)
```

를 확률 1로 계산할 수 있으면 `K`가 relation ledger의 공동 route가 된다.

## Gács-Körner common part

유한 `X,Q`의 joint support로 bipartite graph를 만든다.

```text
vertex: X의 값들과 Q의 값들
edge:   P(X=x,Q=q) > 0
```

connected component ID가 양쪽에서 결정적으로 계산 가능한 최대 common variable이다. union-find/DFS로
구할 수 있으며 dense embedding이나 거리함수가 필요 없다.

```text
K(x) = component(x)
K(q) = component(q)
```

이는 Cycle217의 two-sided route를 정확한 수학 객체로 바꾼 새 경계다.

## GLIM learner + ledger로 옮긴 최선형

```text
State:
  source/query literal dictionaries, paired-support edges, component IDs,
  component별 value/exception ledger, GLIM-C state.

Write(address,value):
  paired source X의 component K(X)에 raw value와 evidence를 기록.

Compose:
  support-edge union 후 component union; value count와 exception multiset 합성.

Read(query,state):
  current Q만으로 K(Q)를 계산해 해당 component rows만 Gather.

Credit:
  legal next-bit prequential NLL + support edges + component map + exception bits.

LegalOutput:
  component posterior를 GLIM-C legal branch에서 exact normalize.
```

address와 value는 분리되고 source/query가 같은 key를 독립 계산하므로, mechanism 자체는 HBR의
`block ID를 query가 어떻게 아는가` 빈칸을 정확히 겨냥한다.

## 본질적 blocker 1 — pair가 먼저 필요하다

joint support edge `(x,q)`를 관측하려면 어느 source site와 어느 later query site가 한 relation pair인지
먼저 알아야 한다. 가능한 공급원은 다음과 같다.

| pair 생성법 | 환원 |
|---|---|
| explicit definition·반복·delimiter | Cycle104: 실제지만 희소·TOKEN-invariant |
| connector/stack scope | Cycle119/120/220: relation type만 주고 content pair 미정 |
| fixed lag/window | gapped n-gram/co-occurrence ledger |
| 모든 past-current pair | quadratic support ledger |
| parser/coreference/semantic label | supplied schema |
| learned similarity | vector/metric selector |

GK common part는 주어진 paired relation의 공통키를 추출하지, raw sequence에서 pair site를 발명하지 않는다.

## 본질적 blocker 2 — noise edge 하나가 component를 합친다

exact common part는 support의 확률값이 아니라 `0인가 양수인가`만 본다. 서로 다른 두 의미 block 사이에
희귀한 다의성·오표기·공통 기능어 edge 하나가 있어도 components가 합쳐진다. natural text의 support가
connected면 `K`는 상수이고 common information은 0이다.

유한 sample에서 희귀 edge가 아직 안 보이면 가짜 component가 많이 생긴다. sample이 커질수록 그 components가
합쳐질 수 있어 online route ID가 불안정하다. edge threshold를 넣으면 exact common part가 아니라
approximate co-clustering/block model이 되며 HBR·topic·graph partition 계열로 돌아간다.

## 기존 graph 계열과의 비동형·동형 경계

```text
새로 남는 것:
  양쪽이 독립 계산 가능한 exact common key의 최대치가 support component라는 정리.

동형인 저장대수:
  observed bipartite incidence graph + connected-component index.

Cycle67/68과 차이:
  multihop successor prediction이나 transpose query가 아니라, 두 view의 공통 결정함수 존재조건을 판정.

Cycle128 HBR과 차이:
  stochastic block posterior가 아니라 zero-error deterministic component.

다시 합쳐지는 지점:
  noisy support에서 유용한 approximate partition을 만들면 HBR/topic/co-clustering이 됨.
```

## 근본·형식·공학 판정

```text
근본 구조:
  X,Q를 raw GLIM signed literal·legal boundary tuple로 유지할 수 있다.
  component 계산 중 token embedding으로 치환하지 않는다.

형식 계약:
  fixed support에서 f(X)=g(Q)는 exact하고 component union은 associative/idempotent다.
  online edge 추가로 component가 merge되면 과거 route를 재작성해야 한다.

공학 경로:
  sparse support graph와 union-find는 edge당 거의 상수 갱신이 가능하다.
  support edge·vertex map·value ledger 총 bits와 component merge 재배치 비용을 숨기지 않는다.

generic 부분:
  Gács-Körner common information, bipartite connectivity, union-find.

GLIM 고유분:
  canonical proper-part가 TOKEN/SHUFFLE보다 더 높은 stable component entropy와 더 적은 route bits를
  만드는 부분이며 아직 증거 없음.

미확인 주장:
  자연 paired GLIM views의 true support가 nontrivial components를 유지하는지.
```

## 판정

```text
맞음:
  두 raw view가 vector 없이 같은 주소를 독립 계산할 수 있는 정확한 조건과 최대 key를 얻었다.
  학습기=component route, 장부=value/exception 역할분리에 직접 맞는다.

틀림:
  support component가 raw source-query pair 자체를 발견한다.
  finite sample의 disconnected graph가 자연언어의 안정된 semantic key라는 주장.

미확인:
  GLIM proper-part를 보존한 natural paired support에서 nontrivial GK common information이
  heldout에서도 남고 matched controls보다 route당 bits와 BPC를 함께 줄이는지.
```

exact GK route는 새 **이론 관문**으로 보존하지만 아직 실험 후보는 아니다. 다음은 noisy support에서도
양쪽이 future 없이 합의하는 approximate common key의 가능·불가능 경계를 감사한다.

## 1차 출처

- Gács & Körner, *Common Information Is Far Less Than Mutual Information*:
  https://cs-web.bu.edu/faculty/gacs/papers/commoninf.pdf
- Salamatian, Cohen & Médard, *Efficient Coding for Multi-source Networks using Gács-Körner Common Information*:
  https://arxiv.org/abs/1601.06882
- Baudot et al., *An Information Theoretic Condition for Perfect Reconstruction*:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10814784/
- Yu & Tan, *Common Information, Noise Stability, and Their Extensions*:
  https://arxiv.org/abs/2211.01788

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE67_SPARSE_RELATION_GRAPH_QUERY_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE68_SELF_DUAL_RELATION_QUERY_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE104_NATURAL_PAIRED_SIGNAL_MASS_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE128_HBR_BLOCK_RELATION_CANDIDATE_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE217_TWO_SIDED_ANCHOR_ROUTE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE220_STACK_ROUTED_VALUE_LEDGER_REAUDIT_2026-08-30.md`
