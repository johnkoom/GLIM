# GLIM4-P 연속탐색 Cycle 219 — gapped episode rule과 예측장부 환원

날짜: 2026-08-30  
판정: `ENGINEERING_ROLE_SPLIT_VALID__PREDICTOR_REDUCES_TO_GAPPED_NGRAM_LEDGER_WITHOUT_GLIM_OWNERSHIP`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 후보

Frequent episode mining은 raw event stream에서 간격을 허용한 ordered antecedent를 찾고, 그 뒤의
consequent를 rule로 저장한다. DEER류는 distant consequent와 작은 antecedent를 골라 조기예측에 쓴다.
이는 외부 parse나 vector 없이 `learner=route pattern`, `ledger=consequent count` 역할을 실제로 나눈다.

```text
GLIM event episode E = e1 ...gap... ek
rule row              E -> next legal event y with count/confidence
```

## 성공원인

- irrelevant gap event를 무시해 fixed suffix보다 먼 dependency를 잡을 수 있다.
- minimal occurrence와 non-overlap count가 긴 pattern의 중복 과대계상을 줄인다.
- streaming/window 알고리즘은 recent event stream에서 episode support를 근사 유지할 수 있다.
- consequent별 count를 분리하면 learner가 ledger 출력확률을 중복하지 않는다.

이 원리는 사용자의 학습기·장부 분리와 맞지만, 의미주소가 아니라 관측 episode의 predictive association이다.

## GLIM 이식

```text
State:
  active episode automata, frequent GLIM literal patterns, pattern->successor count ledger.

Write:
  raw legal GLIM event가 오면 active automata를 전진하고 완료 episode의 successor count를 갱신.

Compose:
  fixed pattern bank의 automaton transfer와 boundary partial-match를 합성.

Read:
  현재 완료된 episode row들의 consequent count만 Aggregate.

Credit:
  prequential legal next-bit NLL + pattern dictionary bits + active state bits + count bits.

LegalOutput:
  GLIM-C legal branch 안에서 episode posterior를 정규화.
```

## 기존 계열 환원

pattern bank를 고정하면 finite automata product이고, pattern을 corpus와 함께 늘리면 gapped n-gram table이다.

```text
모든 episode 명시       -> combinatorial pattern ledger
support threshold/prune -> selected gapped n-gram ledger
모든 subsequence 암시   -> Cycle77 subsequence feature-next count
작은 relevant alphabet -> Cycle93/97 TSL finite quotient
episode exemplar top-K  -> subsequence kernel/kNN follower vote
```

Cycle77은 모든 exemplar를 합치면 subsequence별 feature-next count로 factorize됨을 이미 닫았다. 이번 episode
mining은 그 feature 중 빈번한 행만 명시적으로 고르는 공학 최적화다. 예측함수의 새 상태대수는 아니다.

## 과거 직접증거

GLIM3-108A의 raw 58-bit composed skip-gram은 12,096-byte shared binary composer로 ordered adjacent context를
배웠고 aligned top-1이 control보다 `+5.603%p` 높았다. 그러나 term-disjoint definition advantage는
`-0.007457`, relation dev paraphrase BA는 `0.46875`로 의미·관계 전이에 실패했다.

따라서 raw GLIM event의 분포연결을 학습할 수 없다는 주장은 틀리지만, gap을 허용하면 의미 route가 생긴다는
증거도 없다. exact event identity는 fixed compiler를 가진 TOKEN이 그대로 모사한다.

## 비용

episode 길이·gap·alphabet을 늘리면 후보 수가 조합적으로 증가한다. 최소 occurrence, prefix tree, active
automata는 scan과 중복을 줄이지만 실제 frequent pattern 수와 successor ledger bits를 없애지 않는다.

```text
total bits = pattern dictionary + active automata + successor counts + exceptions
```

GLIM이 이 합계를 controls보다 줄이는 자연 proper-part law가 없으면 단순 event encoding 변경이다.

## 글림 근본·형식·공학 판정

```text
근본:
  event를 raw GLIM literal·legal boundary로 두면 provenance는 보존된다.

형식:
  finite pattern bank는 regular predictor, growing bank는 gapped context ledger다.
  arbitrary source value를 later query가 역조회하는 기능은 없다.

공학:
  learner/ledger 역할분리는 깨끗하고 streaming count도 가능하다.
  pattern explosion과 irregular active-state update가 병목이다.

GLIM 고유분:
  canonical proper-part가 같은 episode law를 더 적은 pattern bits로 표현하는 부분뿐이며 현재 미확인.

generic 부분:
  frequent episode mining, association rule, automaton/count ledger.
```

## 판정

```text
맞음:
  간격 있는 raw predictive law를 vector 없이 학습하고 장부로 분리할 수 있다.

틀림:
  frequent episode가 새 semantic inverse-address 알고리즘이다.
  gap/minimal-window 최적화가 Cycle77의 gapped feature ledger와 비동형이다.

미확인:
  canonical GLIM proper-part가 selected episode dictionary와 heldout BPC를 matched controls보다
  동시에 유의하게 줄이는 자연법칙.
```

기존 skip/subsequence 실패원인의 폭·gap·threshold 튜닝이므로 코드를 열지 않는다.

## 1차 출처

- Patnaik et al., *Efficient Episode Mining of Dynamic Event Streams*:
  https://www.microsoft.com/en-us/research/publication/efficient-episode-mining-of-dynamic-event-streams/
- Fahed et al., *DEER: Distant and Essential Episode Rules for Early Prediction*:
  https://doi.org/10.1016/j.eswa.2017.10.035
- Tatti, *Significance of Episodes Based on Minimal Windows*:
  https://arxiv.org/abs/1902.02755

## 내부 근거

- `GLIM3_108A_결과판정.md` (git `0446671^`)
- `glim3_108a_frame_composed_binary_skipgram_results.json`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE77_ORDERED_SUBSEQUENCE_KERNEL_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE93_TIER_SKIP_SUBREGULAR_STATE_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE97_TSL_FINITE_QUOTIENT_CORRECTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE218_CORRELATIVE_PAIR_VALUE_CARRIER_AUDIT_2026-08-30.md`
