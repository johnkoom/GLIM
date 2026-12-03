# GLIM4-P 연속탐색 Cycle 239 — 최근 memory route 문헌 폐쇄

날짜: 2026-08-30  
범위: 이론·문헌 감사만 수행. 코드·학습·CPU·GPU 실행 없음.  
GOAL 잠금: GLIM 문자의 직접 비트열과 합법 실행·조립 구조가 `State/Write/Compose/Read/Credit/LegalOutput`의 실제 운반자가 되어야 한다. token ID나 dense vector의 입력 장식으로만 쓰는 안은 제외한다.

## 질문

최근 embedding-free memory, parametric memory, associative memory가 Cycle237의 route 정보하한을 넘는 새 원리를 제공하는가?

## 1. MLP Memory — retriever 압축이지 route 탄생이 아니다

ICLR 2026 MLP Memory는 전체 pretraining data에서 **기존 kNN retriever의 행동을 MLP가 모방**하도록 학습한 뒤 Transformer decoder와 확률 보간한다. 논문이 보고한 성능 향상과 2.5배 RAG 대비 추론속도는 양성이지만, 성공원인은 이미 정의된 kNN query-target 분포를 dense parameter에 증류한 것이다.

- State: dense MLP parameter + Transformer decoder state
- Write: 기존 kNN retriever가 만든 target distribution 모방
- Read: decoder query에 대한 MLP distribution
- Credit: retriever imitation/task loss
- 환원: `vector retriever -> parametric vector memory`

raw GLIM bitstream에서 relation site나 instance address를 발명하지 않으므로 후보가 아니다.

## 2. EHAM — 분산 이산 장부도 마지막 cue가 없으면 읽지 못한다

2025 Entropic Hetero-Associative Memory는 객체를 discrete function으로 표현하고 trace들을 고정 크기 table에 겹쳐 저장한다. 서로 연관된 source-target cue 쌍은 4차원 relation에 명시적으로 등록된다. source cue는 target memory plane까지 고르지만, 그 plane 안에서 최종 객체를 고를 target cue가 남지 않아 논문 자체가 이를 `missing cue problem`으로 정의한다.

제안된 random, sample-and-test, sample-and-search는 후보를 생성한 뒤 역방향 거리나 local search로 고른다. 즉:

- association Write에는 source-target pair가 이미 주어진다.
- 첫 Read는 target 후보집합까지만 줄인다.
- 최종 Read는 추가 cue 또는 후보 전수·표본 탐색이 필요하다.
- 겹침 장부는 storage를 분산시키지만 instance route 정보는 만들지 않는다.

이는 Cycle237의 결론을 독립 확인한다. multi-cue intersection은 list 크기 `L`을 줄일 수 있지만, 원문 GLIM 문맥에서 source와 query가 공유하는 cue가 먼저 관측되어야 한다.

## 3. OLIFANT와 함께 본 세 계열의 공통 환원

| 계열 | State/Write | Read route | GLIM 환원 |
|---|---|---|---|
| OLIFANT | token-context prefix trie | 최근 4-token exact overlap | exact token ledger |
| MLP Memory | kNN 행동을 dense MLP에 증류 | vector/decoder query | dense parametric memory |
| EHAM | 명시 pair를 higher-order table에 중첩 | supplied cue + sample/search | association ledger + list search |

세 계열 모두 `exact shared key`, `dense similarity`, `supplied association cue` 중 하나를 이미 받는다. raw bitstream만으로 query-specific occurrence route를 새로 만드는 제4 원리는 확인되지 않았다.

## GLIM six-mechanism 판정

- **State**: GLIM proper-part와 legal path만으로는 occurrence address가 없음.
- **Write**: exact context 또는 명시 source-target pair를 쓰면 장부는 만들 수 있음.
- **Compose**: table overlap과 law compression은 가능하지만 pairing을 식별하지 않음.
- **Read**: query가 `m`개 active occurrence에서 list `L`을 고르려면 대략 `log2(m/L)` route evidence bit가 필요함.
- **Credit**: roundtrip·imitation은 이미 주어진 route를 재현할 뿐 올바른 natural relation을 단독 식별하지 못함.
- **LegalOutput**: GLIM-C가 합법 출력을 보장해도 어떤 memory row를 읽을지는 정하지 않음.

## 판정

`NO_NEW_ROUTE_PRIMITIVE__RECENT_MEMORY_SUCCESSES_USE_VECTOR_RETRIEVAL_EXACT_KEYS_OR_SUPPLIED_ASSOCIATION_CUES`

새 코드나 튜닝을 열지 않는다. 다음 후보는 natural corpus에서 별도 parser·schema·token identity 없이 다음을 먼저 증명해야 한다.

1. source-query shared cue의 자연 발생 질량 `>=5%`
2. active candidate `m`, returned list `L`, 관측 route evidence bits 명시
3. `log2(m/L)` 하한과 양립하는 선택 정확도
4. matched TRUE가 SHUFFLE/TOKEN보다 `>=0.03 BPC` 우세할 one-shot 폐기 기준

이를 못 내면 learner가 아니라 A형 장부 layout 또는 기존 exact/list/adaptive retrieval의 반복이다.

## 출처

- MLP Memory, ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/hash/d72ae75abaa70a3b19c5d4f436c680d1-Abstract-Conference.html
- The missing cue problem in hetero associative memory retrieval, Scientific Reports 2025: https://www.nature.com/articles/s41598-025-07963-x
- Memory-based Language Models / OLIFANT, 2025: https://arxiv.org/abs/2510.22317
