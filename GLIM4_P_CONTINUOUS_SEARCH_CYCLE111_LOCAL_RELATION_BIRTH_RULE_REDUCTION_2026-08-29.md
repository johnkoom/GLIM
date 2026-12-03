# GLIM4-P 연속탐색 Cycle 111 — 국소 관계생성 학습규칙 환원

작성일: 2026-08-29  
판정: `NO_NEW_HYPOTHESIS__LOCAL_RULE_DOES_NOT_CREATE_BINDING_QUERY`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문

raw occurrence에서 새로운 relation law를 생성하면서 같은 규칙이 inverse query까지 만드는 국소 학습법이 있는가?

## 후보 A — predictive Hebbian structural plasticity

source GLIM literal과 이후 legal choice가 반복 동시활성되면 sparse edge를 만들고, 예측오차가 줄지 않으면 edge를 지운다.

```text
State: sparse source->target weighted edge graph
Write: delayed coactivation으로 edge 생성
Compose: edge union + weight 합산
Read: current target/query와 incident edge 조회
Credit: local prediction error 또는 STDP
LegalOutput: GLIM-C normalization
```

### 환원

edge identity가 raw literal pair면 co-occurrence/PPMI/sparse associative matrix 장부다. source와 target을 latent cell로 합치면 predictive quotient/vector state다. inverse read를 위해 양방향 index를 두어도 저장정보는 같다. 45~53, 153, 202~212 계열과 같은 상태대수다.

판정: `REJECT_HEBBIAN_EDGE_LEDGER`.

## 후보 B — Boolean clause structural learning

여러 GLIM literal의 conjunction이 future legal choice를 예측하면 clause를 만들고 Tsetlin식 local feedback으로 literal을 넣고 뺀다.

```text
State: bounded clause bank
Write: literal include/exclude automata
Compose: clause conjunction/disjunction
Read: firing clause vote
Credit: target branch feedback
LegalOutput: branch vote normalization
```

### 환원

bounded clauses는 고정 literal family 안의 Boolean predictive state다. raw address/value variable을 만들지 못하고, 자유 variable Horn clause로 확장하면 relational Tsetlin/ILP/program search가 된다. 최신 Tsetlin 연구도 clause가 Boolean feature conjunction을 학습하는 구조이며 variable grounding을 raw stream에서 발명하는 증거가 아니다.

판정: `REJECT_BOOLEAN_CLAUSE_REPLAY`.

## 후보 C — local predictive neuron/spike anticipation

각 cell이 자신의 synaptic input을 가장 잘 예측하는 delayed source를 강화해 sequence relation을 스스로 만든다.

```text
State: synaptic weight matrix + neuron state
Write: local predictive plasticity
Compose: recurrent dynamics
Read: current activation으로 weighted retrieval
Credit: single-neuron predictive objective
LegalOutput: 별도 GLIM-C head
```

### 환원

관계는 결국 key/value vector 또는 synaptic matrix에 저장된다. local credit은 가능하지만 address/content/query binding의 표현형을 바꾸지 않는다. SNN·Hebbian associative memory·fast-weight 계열이며 GLIM literal이 input 뒤에 남는다는 소유권도 없다.

판정: `REJECT_LOCAL_CREDIT_ON_VECTOR_MATRIX_STATE`.

## 근본·형식·공학 카드

```text
근본 구조:
  raw GLIM literal을 학습 입력으로 유지할 수는 있으나 legal/component 구조가 relation law를
  특별히 줄인다는 인과가 없음.

형식 계약:
  edge graph는 inverse read 가능하지만 corpus-growing, clause는 bounded하나 variable binding 없음,
  synaptic state는 vector/matrix predictive state.

공학 경로:
  bit clause와 sparse edge는 hardware-friendly 가능성이 있으나 같은 품질 실측 전 미확인.

generic 부분:
  Hebbian/STDP, associative memory, Tsetlin clause, recurrent plasticity.

GLIM 고유분:
  matched TRUE가 TOKEN/SHUFFLE보다 작은 edge/clause/sample을 쓴다는 증거 0.

미확인 주장:
  natural nonlocal +0.05 BPC, ownership +0.03 BPC, Transformer 우위.
```

## 결론

국소 credit은 `어느 연결을 강화할지`는 학습하지만 `무엇을 주소·내용·query로 묶을지`의 표현형을 공짜로 만들지 않는다. raw literal pair를 그대로 쓰면 장부, clause로 일반화하면 Boolean/program search, cell state로 압축하면 vector/matrix다.

따라서 Hebbian, STDP, structural plasticity, Tsetlin, local predictive neuron을 새 GLIM-P로 구현하지 않는다.

## 1차 근거

- local predictive rule에서 sequence anticipation/STDP 출현: https://pubmed.ncbi.nlm.nih.gov/37604825/
- key-value memory의 Hebbian matrix 구조: https://proceedings.neurips.cc/paper/2021/file/bacadc62d6e67d7897cef027fa2d416c-Paper.pdf
- Tsetlin clause가 Boolean conjunction을 학습하는 구조: https://doi.org/10.1016/j.patcog.2025.113028
