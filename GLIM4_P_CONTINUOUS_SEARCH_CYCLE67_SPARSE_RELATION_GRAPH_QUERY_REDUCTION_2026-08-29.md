# GLIM4-P 연속 이론탐색 67차 — 희소 관계그래프 전역질의 환원

작성일: 2026-08-29  
상태: `ONE_HOP_SIGNAL_REAL__MULTIHOP_REDUCES_TO_VECTOR_PROOF_OR_LEDGER`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_67
```

## 활성 GOAL 카드

```text
활성 GOAL:
  raw GLIM 비트가 의미기관에서 사라지지 않는 고유 일반 예측 알고리즘.

미해결 병목:
  작은 학습기관이 큰 장부에서 현재 문맥과 관련된 과거만 고르는 비벡터 global query.

후보 메커니즘:
  GLIM fragment와 occurrence를 희소 관계그래프 노드로 보존하고, 현재 fragment에서
  시작한 typed path traversal로 과거 successor를 읽는다.

직접 측정값:
  direct edge 대비 path-only NLL 증분, nonlocal path mass, TRUE/SHUFFLE/TOKEN,
  graph bytes, 방문 edge 수, latency와 energy.

우회 방지:
  지식검색 응용이 아니라 다음 legal GLIM choice의 일반 예측만 다룬다.
```

## 실제 양성 출발점

기존 `Fragment Co-occurrence Graph` 100K 결과는 초·중·종과 두 조각 조합을 source node로,
64글자 안의 다음 GLIM codeword를 edge value로 저장했다. dense embedding은 없었고 각 arm의
edge 배열은 `20,187,072 bytes`였다.

```text
bigram 대비 TRUE gain  = +0.177164 BPC
SHUFFLE 대비 TRUE       = +0.009771 BPC
TOKEN 대비 TRUE         = +0.012238 BPC
query coverage           = 100%
```

따라서 **희소 GLIM fragment 장부가 전혀 무신호라는 말은 틀리다.** 다만 목표문턱
`+0.05 BPC`에는 실패했고, 대부분의 이득은 controls에도 존재하는 generic co-occurrence였다.

## 새 종이 후보 — typed alternating path query

직접 fragment→successor 한 번만 읽지 않고 다음 bipartite graph를 유지한다.

```text
occurrence node o_t
  --HAS_PART/position--> canonical GLIM choice-prefix node z
  --FOLLOWED_BY/delta--> successor occurrence o_(t+delta)
```

현재 context의 part node에서 출발해 relation type과 방향을 보존한 non-backtracking path만
열거하고, 도달한 successor raw leaf의 legal branch 질량을 읽는다.

```text
State:
  bounded persistent sparse edge store D + 현재 context의 occurrence roots W(T).

Write(address,value):
  address = typed ordered path prefix, value = raw successor GLIM leaf occurrence.

Compose(S_A,S_B):
  node ID를 충돌 없이 합치고 경계의 FOLLOWED_BY edge만 추가.

Read(query,state):
  현재 GLIM parts를 root로 갖는 typed non-backtracking path들의 successor 집계.

Credit:
  path type별 successor next-choice prequential NLL 증분.

LegalOutput:
  도달 leaf의 bit를 GLIM-C legal choice와 교차한 뒤 공동 정규화.
```

표면상 불변량은 node score vector가 아니라 `raw-leaf provenance를 가진 typed path multiset`이다.

## 코드 전 상태대수 환원

깊이 `k`, 평균 분기수 `d`일 때 exact path multiset은 최악 `Theta(d^k)`로 증가한다. 이를
처리하는 선택지는 네 가지뿐이다.

1. **끝점별 질량으로 합친다.** 그래프 노드마다 값을 가진 sparse/dense message vector와
   adjacency propagation이다. raw provenance를 버리면 사용자가 금지한 vector predictive state다.
2. **경로를 개별 보존한다.** ordered proof path/DAG가 되어 CBPD와 같은 상태 불변량이다.
3. **빈번한 경로를 영구 row로 materialize한다.** path table/knowledge-graph ledger이며 `D`가
   발견 path 수와 함께 증가한다.
4. **beam/top-k로 자른다.** 어떤 path를 남길 selector가 다시 원래 global query 문제다.

즉 다중 graph traversal은 새 다섯 번째 질의 매질을 만들지 않는다. vector를 쓰지 않으려면
proof 수 또는 materialized ledger 비용을 그대로 지불한다.

## 자연자료 반례

1. 기존 FCG는 query coverage가 이미 `1.0`이었다. 실패는 현재 fragment에서 graph에 닿지
   못해서가 아니라 TRUE 고유 predictive relation이 작아서였다.
2. FCG의 TRUE-control 차이는 `0.009771/0.012238 BPC`로 이번 등록선 `0.03 BPC`에도 못 미친다.
3. exact 2-hop proof를 가진 CBPD는 합성에서 성공했지만 자연 1M에서 Predict template
   `0/2,048`, proof gain `0`, nonlocal proof mass `0%`였다.
4. 따라서 hop 수를 늘리는 것은 새 relation birth 증거가 아니라 FCG의 폭 조정 또는 CBPD
   proof 확장이다. 둘 다 봉인된 수리판이다.
5. full-character/co-occurrence node를 추가하면 신호는 커질 수 있지만 일대일 TOKEN graph도
   같은 경로를 가지므로 GLIM 고유분이 아니다.

## 근본·형식·공학 카드

```text
근본 구조:
  canonical choice-prefix를 part node와 legal output으로 직접 쓴다.

형식 계약:
  raw leaf provenance, typed edge 순서, collision-free compose, legal mass 1은 정의 가능하다.

공학 경로:
  작은 Theta는 가능하지만 exact multihop은 d^k 경로폭 또는 큰 D를 요구한다.

generic 부분:
  co-occurrence graph, random walk/message passing, path query.

GLIM 고유분:
  FCG에서 직접 측정된 +0.009771/+0.012238 BPC뿐이며 문턱 미달이다.

미확인 주장:
  더 긴 path가 controls보다 선택적으로 GLIM 의미를 증폭한다는 주장.
```

## 판정

```text
판정: BLOCKED_REPEAT__MULTIHOP_GRAPH_IS_FCG_REPAIR_OR_CBPD_PATH_EXPANSION
```

희소 관계그래프로 의미를 찾는 방식은 작은 학습 파라미터와 큰 장부를 만들 수 있다. 그러나
현재 증거에서 GLIM 고유 신호는 작고, 다중 경로는 vector message state·proof DAG·영구 path
ledger·미해결 selector 중 하나로 환원된다. 코드·학습·GPU는 열지 않는다.

다음 탐색은 `graph에 무엇을 더 연결할지`가 아니라, raw 흐름에서 **edge type 자체가 어떻게
미래오차로 태어나며 동일 edge가 역방향 query로 재구성되는지**를 닫힌 식으로 내야 한다.

## 내부 근거

- `GLIM4_01_FRAGMENT_COOCCURRENCE_GRAPH_100K.json`
- `GLIM4_01_FRAGMENT_COOCCURRENCE_GRAPH_사전설계.md`
- `GLIM4_P_CBPD_1_10_50_VERDICT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE50_NATURAL_POSITIVE_INTERSECTION_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE61_INCREMENTAL_BINDING_SIGNAL_CENSUS_2026-08-29.md`

