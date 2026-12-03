# GLIM4-P 연속탐색 Cycle 204 — 최근 symbolic·retrieval·identification 문헌 감사

날짜: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__RECENT_METHODS_PRESUPPOSE_SYMMETRY_RELEVANCE_OR_SEMANTIC_PARTITION`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 감사 질문

최근 문헌의 성공원인만 추출해 다음 빈칸을 메울 수 있는지 본다.

```text
raw GLIM bits
  -> target/schema/vector 없이 relation class Write
  -> bit append에 닫힌 discrete Compose
  -> query-selective Read
  -> heldout next-bit gain
```

GLIM의 합법 초중종 실행·조립은 끝까지 보존하되, 그것이 자연언어 의미대칭을 자동 공급한다고 가정하지 않는다.

## 성공원인 환원

| 문헌 | 실제 성공원인 | GLIM에 빠진 선행조건 | 판정 |
|---|---|---|---|
| Wang & Wang 2025 symbolic emergence | 알려진 finite Abelian group task, one-hot 입력, `G`-invariance와 연속 gradient flow | 자연 말뭉치의 group action·invariance가 공급되지 않음 | supplied algebra + vector learner |
| Expansion Span | pretrained Hybrid SSM/Attention이 query relevancy로 먼 token을 retrieval | relevance scorer·token state·attention이 이미 있음 | vector retrieval; raw relation birth 아님 |
| Semantic Observation Kernel v2 | prespecified meaning cells와 독립 reference posterior를 잇는 inverse/calibration | 의미분할과 target posterior가 외부 설계로 공급됨 | state recovery이지 state discovery 아님 |
| Latent-state observability | Transformer trajectory와 token observation의 observability/Nerode 분석 | dense vector Transformer state가 선행 | 분석도구이지 GLIM learner 아님 |

### 1. symbolic emergence에서 가져올 것

성공의 원인은 `symbolic`이라는 이름이 아니라 task에 이미 존재하는 group symmetry가 학습공간을 제한한다는 점이다.
논문의 예시는 finite Abelian group 원소의 곱을 one-hot 입력·출력으로 학습하고, 이상화된 연속
gradient-flow가 `G`-invariant manifold로 모이는 경우다.

GLIM legal composition은 compiler monoid를 주지만, 자연 next-bit 분포가 그 monoid action에 불변이라는
증거는 없다. group tag를 임의로 붙이면 Cycle110 supplied-symmetry 반복이다.

### 2. retrieval에서 가져올 것

장기기억은 단순 recency가 아니라 현재 query와의 relevance로 골라야 한다는 원리는 맞다. 그러나 Expansion
Span은 pretrained hybrid model의 relevance와 attention 슬롯을 사용한다. 이를 제거하고 exact bit match로
바꾸면 posting/cache/index가 되고, 새로운 관계주소 Write는 생기지 않는다.

### 3. identification에서 가져올 것

Semantic Observation Kernel의 유효한 핵심은 관측이 지운 구별은 어떤 inverse도 복구할 수 없다는 점이다.
논문 자체도 phrase grouping을 prespecified semantic cells로 두고, reference posterior를 독립 공급한다.
문법·담화·phrase meaning 학습은 범위 밖이며 filtering/transition도 별도 모델이 필요하다고 명시한다.

GLIM에 적용되는 결론은 다음 한 줄이다.

```text
두 hidden relation이 모든 future observable law에서 같다면
passive next-bit loss만으로는 둘을 다른 의미상태로 식별할 수 없다.
```

따라서 현재 목표의 `의미`는 외부 인간 의미가 아니라, 먼저 future law를 다르게 만드는 **predictive relation**으로
한정해야 한다. 그보다 강한 의미 정체성은 intervention·label·schema 없이는 미확인이다.

## 여섯 메커니즘 감사

```text
State:       세 문헌 모두 group element, vector hidden state, declared semantic state 중 하나를 선행
Write:       gradient/vector update 또는 paired calibration; raw GLIM 공동주소 Write 없음
Compose:     supplied group law 또는 vector network; 새 discrete Compose 없음
Read:        attention relevance 또는 calibrated inverse; query가 선행
Credit:      supervised group target, LM fine-tune, reference posterior
LegalOutput: GLIM-C를 연결할 수 있으나 문헌 고유 성과는 아님
```

## 다음 비동형 조건

문헌 아이디어를 다시 열려면 먼저 자연자료에서 아래 중 하나가 필요하다.

1. GLIM legal action 아래 next-bit law가 유지되는 nontrivial empirical invariance.
2. pretrained vector scorer 없이 later query와 past write가 충돌하는 discrete relevance key.
3. 외부 semantic cell 없이 future intervention으로 식별되는 compact relation partition.

그리고 그 partition은 Cycle203의 right-congruence와 TRUE/SHUFFLE/TOKEN ownership gate를 함께 통과해야 한다.

## 판정

```text
맞음:
  symmetry, relevance selection, identifiability는 성공 알고리즘의 필수 원리다.

틀림:
  최근 문헌이 raw GLIM bit에서 의미주소를 스스로 출생시키는 알고리즘을 제공한다는 주장.
  symbolic이라는 명칭만으로 vector/외부 schema 의존이 사라진다는 주장.

미확인:
  자연 GLIM bitstream에 externally supplied하지 않은 predictive symmetry가 존재하는지.
```

## 1차 출처

- Wang & Wang, `Why Neural Network Can Discover Symbolic Structures with Gradient-based Training`, NeuS 2025:  
  https://neus-2025.github.io/files/papers/paper_19.pdf
- Nunez et al., `Expansion Span: Combining Fading Memory and Retrieval in Hybrid State Space Models`, 2025 revision:  
  https://arxiv.org/abs/2412.13328
- Dixon, `Identification and Honest Recovery from Semantic Observation Kernels`, 2026 v2:  
  https://arxiv.org/abs/2607.23130
- Liu et al., `Observability of Latent States in Generative AI Models`, ICLR 2025 workshop:  
  https://iclr.cc/virtual/2025/34254
