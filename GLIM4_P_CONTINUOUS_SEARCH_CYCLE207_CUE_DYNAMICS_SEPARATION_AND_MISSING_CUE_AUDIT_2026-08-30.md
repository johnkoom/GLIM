# GLIM4-P 연속탐색 Cycle 207 — Cue·Dynamics 분리와 Missing-Cue 감사

날짜: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__DISTRIBUTED_MEMORY_STILL_REQUIRES_A_TARGET_CUE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 문헌에서 확인한 공통 병목

### Daniels et al. (2026)

symbolic label로 중단된 동역학을 재개하는 toy에서 Transformer의 첫 재개값은 label-based associative recall이,
그 뒤 값들은 label-agnostic continuation mechanism이 담당했다. label은 매 예제 무작위로 다시 배정되지만
query 시점에는 어느 sequence를 재개할지 지정하는 open label이 명시적으로 주어진다. 입력은 one-hot label과
5차원 state이고 모델은 GPT-2 Transformer다.

유효한 원리: `어느 기억인가`를 고르는 cue binding과 `그 기억을 어떻게 전개하는가`는 서로 다른 문제다.
GLIM의 suffix learner가 동역학을 잘 예측해도 target cue 생성 문제가 자동으로 풀리지 않는다.

### The missing cue problem (Scientific Reports, 2025)

이산 feature-value 표와 4차원 hetero-associative relation memory도 source cue로 target memory plane을 고른 뒤,
target object를 재구성할 두 번째 cue가 없어지는 문제가 생긴다. 제안된 복구는 random, sample-and-test,
search-and-test이며, 실제 object function은 MNIST/EMNIST용 CNN·GRU autoencoder/classifier가 공급한다.

유효한 원리: 분산·중첩 저장 자체는 target-side query를 만들지 않는다. search나 supplied object code가 필요하다.

### L*LM (2025)

DFA는 expert demonstrations와 natural-language specification에서 학습하며 LLM이 membership query에 답한다.
이는 formal state discovery의 효율을 보이지만 raw passive GLIM bitstream에서 외부 질의자 없이 상태를 출생시키는
방법은 아니다.

## GLIM 근본·형식·공학으로 번역

관계 `A -> B`를 읽으려면 단지 관계 장부 `T_AB`만 있어서는 부족하다. source cue `q_A`로부터 target-side
cue를 생성하는 연산이 필요하다.

```text
q_B = Q(A -> B, q_A, State)
output = Read_B(State_B, q_B)
```

GLIM-P 후보는 `Q`가 canonical bit execution에서 학습되고 관계 합성 뒤에도 대상 identity를 보존함을 보여야 한다.

```text
Q(A -> C, q_A) = Q(B -> C, Q(A -> B, q_A))
```

이 식은 성공을 보장하는 가정이 아니라 falsifiable한 cue-conservation gate다.

## 가능한 구현의 환원

| `Q` 구현 | 실제 정체 | 판정 |
|---|---|---|
| 관계 pair마다 target key 저장 | exact ledger/knowledge graph | relation 수만큼 성장 |
| 공유 reversible transform | groupoid/edit program | 기존 groupoid·telescoping 감사로 환원 |
| 유사한 target을 검색 | vector/metric/attention | GLIM bit 고유성 소실 |
| 전 target sample/search-and-test | exhaustive retrieval | predictor가 아니라 검색·검증기 |
| 인간 schema/label/member query | supplied program/specification | open-world raw 학습 아님 |

## 여섯 메커니즘 검사

```text
State:       문헌마다 supplied label, object code, DFA 또는 dense hidden state
Write:       association 또는 dynamics 저장은 가능
Compose:     target identity 보존을 raw GLIM bit에서 증명하지 않음
Read:        label, second cue, search 또는 membership query 필요
Credit:      supervised task/MSE/classifier/LLM answer에 의존
LegalOutput: GLIM canonical projection과 무관
```

## 판정

맞음: 장부와 학습기를 효율화하는 것만으로는 부족하고 cue binding과 continuation을 분리해 설계해야 한다.  
틀림: 분산 장부를 만들면 target cue가 저절로 생긴다는 주장.  
미확인: raw GLIM bit의 합법 실행 경계가 외부 label 없이 합성 가능한 target cue를 제공하는지.

새 후보로 승격하려면 `Q`를 pair 장부·vector search·외부 schema 없이 정의하고, TRUE에서만 target identity와
future-law gain이 남는 train-only falsifier를 먼저 제시해야 한다.

## 1차 출처

- Daniels et al., *Decomposing Prediction Mechanisms for In-Context Recall*, arXiv:2507.01414v2.
- Sanromán et al., *The missing cue problem in hetero associative memory retrieval*, Scientific Reports (2025).
- Vazquez-Chanlatte et al., *L*LM: Learning Automata from Demonstrations, Examples, and Natural Language*, PMLR 288 (2025).
