# GLIM4-P 연속탐색 Cycle 209 — Associative Knowledge Graph cue 환원

날짜: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__TRANSITIVE_TOURNAMENT_MEMORY_REQUIRES_SUPPLIED_OBJECTS_AND_CONTEXT`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 검사한 외부 양성

Stokłosa et al.의 SSAKG는 각 sequence의 object를 node로 두고, 앞 object에서 뒤 object 전부로 향하는
transitive tournament를 누적한다. 부분 object 집합을 context로 주면 graph 연결과 integer edge weight로
sequence element와 순서를 복원한다. 벡터 임베딩이나 gradient training은 필요 없다.

논문의 sentence 실험은 이미 알려진 15개 word sequence에서 8~10개 word를 context로 제공해 약
`94.7%~97.3%`의 set/order 정확도를 보고했다. 저장 용량은 node 수에 대해 quadratic하게 증가하지만 graph
density가 임계값을 넘으면 유일한 무오류 회수가 불가능해진다.

## GLIM으로 번역한 최선형

```text
State:       GLIM object node와 ordered pair edge-count graph
Write:       한 sequence의 모든 i<j pair에 directed edge/weight 추가
Compose:     동일 node의 edge count를 합산
Read:        supplied context node 집합이 만드는 graph neighborhood를 회수·정렬
Credit:      별도 next-bit 학습 없음; occurrence edge count
LegalOutput: 회수 sequence를 GLIM-C로 직렬화 가능
```

## 왜 현재 GOAL 후보가 아닌가

1. object/word identity가 먼저 주어진다. full-word GLIM code를 node로 바꾸면 token-ID graph와 동형이다.
2. target cue는 사라진 것이 아니라 query에 8~10개 context object로 공급된다.
3. 모든 ordered pair를 저장하므로 relation capacity는 graph ledger 크기로 산다.
4. 평가가 memorized sequence reconstruction이며 passive next-bit prediction이 아니다.
5. GLIM component node로 쪼개면 pair graph는 기존 fragment co-occurrence/FCG 계열이고 collision resolver가 필요하다.

따라서 `그래프 구조가 자동 생성된다`는 표현은 주소·내용·query primitive가 raw GLIM stream에서 출생한다는
뜻이 아니다. supplied object vocabulary와 supplied context가 graph Read를 가능하게 한다.

## 과거 계열 환원

| SSAKG 요소 | GLIM 계열 | 같은 병목 |
|---|---|---|
| object node | full token/exact GLIM address | object identity supplied |
| directed pair edge | sparse relation/co-occurrence ledger | 관계 수만큼 성장 |
| context subset query | explicit multi-key posting lookup | target cue supplied |
| weighted ordering | graph search/ranking | next-bit Credit 아님 |
| virtual position object | position-address ledger | cue를 position으로 저장 |

## 판정

맞음: 비벡터 graph ledger로 sequence order와 association을 보존·회수할 수 있다.  
틀림: 그것이 raw 말뭉치에서 GLIM 고유 의미주소를 학습하는 예측기관이라는 주장.  
미확인: 같은 total bit budget에서 GLIM partial node가 TOKEN/SHUFFLE graph보다 next-bit BPC를 줄이는지.

새 실험은 열지 않는다. 이 미확인은 이미 fragment graph·partial induction 계열의 작은 고유분으로 감사됐고,
node/edge 수나 context 길이 조정은 같은 graph ledger 수리판이다.

## 1차 출처

- Stokłosa et al., *Associative Knowledge Graphs for Efficient Sequence Storage and Retrieval*, arXiv:2411.14480; Computer Methods and Programs in Biomedicine 269 (2025), 108865.
