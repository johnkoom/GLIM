# GLIM4-P 연속탐색 Cycle 167 — EDEN 지수 용량의 총저장 회계

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__EDEN_EXPONENTIAL_VISIBLE_CAPACITY_USES_ONE_HIDDEN_UNIT_PER_MEMORY_AND_EXPLICIT_PATTERN_MATRIX`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU_EXPERIMENT = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE
```

## 사용자 지시·활성 GOAL 잠금

```text
목표:
  raw GLIM 문자-비트와 합법 실행·조립을 유지한 채 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 predictor를 찾는다.

반드시 지킬 것:
  성공 원인을 보존하고 State/Write/Compose/Read/Credit/LegalOutput,
  total state bits, matched TRUE/SHUFFLE/TOKEN을 모두 감사한다.

하면 안 되는 것:
  visible-state 차원만 세고 hidden neuron·synapse·stored pattern을 비용에서 빼거나,
  associative sequence recall을 self-grounded arbitrary relation retrieval로 확대한다.

이번에 허가된 범위:
  새 1차 문헌과 수학적 회계만 감사한다. 코드·CPU 학습·GPU는 열지 않는다.
```

Cycle166이 남긴 병목은 learned routing이 아니라 `joint generative content law`다. 이번 질문은
NeurIPS 2025 EDEN의 `O(gamma^N)` sequence-memory capacity가 relation 수와 함께 자라지 않는 새
기억상태 정리를 제공하는지다.

## 중복 탐색 차단

이번 주기 초기에 검토한 다음 축은 기존 실패와 동형이라 후보로 세지 않았다.

- Walsh/Möbius/Boolean polynomial: successor-Walsh, Möbius-Dual, BDD/Boolean-law 폐쇄와 동형.
- CTW/PPM/PAQ: Cycle21/31/66/71과 GACTM/PPM 자연실험에서 이미 context ledger로 봉인.
- 한국어 음상징: Cycle38/86/125/126에서 general text의 5% 비국소 관문이 닫힘.
- discrete latent/concept paper: Cycle8/163의 posterior vector·supplied latent generative model과 동형.

EDEN은 로컬 계보에 없었고 slow population으로 실제 memory-to-memory transition을 만든다는 점에서
Cycle1의 정적 oscillator attractor와는 다른 새 감사 대상이다.

## EDEN이 실제로 성공한 이유

EDEN은 두 시간척도를 분리한다.

```text
fast population:
  exponential-energy associative network가 현재 memory pattern으로 수렴

slow population:
  직전 memory의 지연 신호를 보존하고 asymmetric cross interaction으로
  현재 minimum을 불안정하게 만들어 정해진 successor memory로 전환
```

이는 `내용 attractor 보존`과 `순서 전이 신호`를 한 평균상태에 섞지 않는 양성 원리다. 논문은
fast feature vector `v`, hidden vector `h`, slow vector `s`를 사용하고, 짧은 시간척도의 energy
function과 memory escape time을 유도한다.

출처: https://proceedings.neurips.cc/paper_files/paper/2025/file/37e9c6d6d23c05d4b81e337875f51117-Paper-Conference.pdf

이 동적 성과는 실제다. 문제는 `지수 용량`이 무엇을 비용으로 세는가다.

## visible capacity와 총저장의 분리

논문의 모델 정의는 다음을 명시한다.

```text
N = feature/input-output neurons
P = hidden neurons, one for each stored memory
xi_i^(mu) in {-1,+1} = memory mu의 N-dimensional stored pattern
```

즉 stored pattern matrix는

```text
Xi = [xi^(1), ..., xi^(P)] in {-1,+1}^{N x P}
```

이고 최소 `N*P`개의 binary pattern coefficient가 필요하다. successor transition도 memory index의
circular order `xi^(mu-1) -> xi^(mu)`를 cross interaction에 직접 넣는다.

논문의 capacity 정의는 `N`에 대한 최대 `P`이며, 본문이 **hidden neuron 수를 무시한다**고 명시한다.
따라서

```text
P = O(gamma^N) memories
```

는 visible feature dimension 대비 capacity다. 같은 식을 총 물리자원으로 쓰면

```text
hidden neurons = P = O(gamma^N)
stored pattern coefficients = N*P = O(N*gamma^N)
```

다. 기억 수당 hidden unit 하나와 N-bit pattern 하나가 증가하므로 arbitrary content의 정보가 사라진
것이 아니다. Cycle58/165의 relation-information lower bound와 모순하지 않는다.

이는 논문의 capacity 정의가 틀렸다는 뜻이 아니다. associative-memory 분야의 visible-neuron capacity와
GLIM이 요구하는 total model-state/parameter/storage capacity가 서로 다른 측정량이라는 뜻이다.

## sequence edge도 자생하지 않는다

EDEN은 random Rademacher memory patterns를 이미 저장했다고 가정하고, `mu-1 -> mu` 순서를 synaptic
cross term에 배치한다. fast state는 현재 pattern과 overlap이 큰 stored memory를 softmax로 고르고,
slow state가 그 memory의 미리 연결된 successor를 활성화한다.

```text
provided:
  memory content xi^(mu)
  memory slot mu
  successor ordering mu-1 -> mu

learned from raw next-loss:
  relation address, value, query, successor edge = 없음
```

따라서 EDEN은 supplied sequence를 견고하게 재생하는 동적 associative store다. raw GLIM history에서
어떤 occurrence를 address로 쓰고 어떤 content를 연결하며 어떤 현재 query가 그것을 읽을지는 만들지 않는다.

## GLIM 이식 종이후보의 즉시 반증

가능한 이식은 다음이다.

```text
GLIM-EDEN:
  각 relation content를 binary GLIM pattern xi^(mu)로 저장하고,
  slow population이 relation sequence를 순서대로 재생한다.
```

그러나 원문 수식대로면 relation마다 hidden unit와 pattern column이 하나씩 생긴다. GLIM pattern을 쓰는 것은
Rademacher vector를 GLIM bit vector로 바꾼 것뿐이며, memory matrix와 successor order ledger는 남는다.
pattern column을 shared rule로 생성하려 하면 Cycle166의 `joint generative content law`가 먼저 필요하다.

즉 EDEN을 붙여도 병목은 해결되지 않고 다음 식으로 되돌아간다.

```text
total bits = stored pattern matrix + hidden units + transition order
           + real parameter precision + runtime state
```

## 여섯 메커니즘·근본·형식·공학 판정

```text
State:
  v in R^N, s in R^N, h in R^P, Xi in {-1,+1}^{N x P}와 memory order다.
  P가 기억 수와 함께 증가한다.

Write(address,value):
  paper는 Xi와 순서를 저장된 것으로 가정한다. raw next-loss의 online address/value Write가 없다.

Compose(S_A,S_B):
  연속 dynamics와 전체 pattern bank는 있지만
  S(A++B)=Compose(S(A),S(B))인 bounded chunk summary가 없다.

Read(query,state):
  noisy/full pattern overlap으로 한 attractor와 미리 연결된 successor를 읽는다.
  arbitrary symbolic query로 분리된 unknown value를 읽지 않는다.

Credit:
  memory transition dynamics와 capacity를 분석한다. 자연 corpus next-loss가 어떤 pattern/edge를
  생성·수정하는 학습식은 제공하지 않는다.

LegalOutput:
  memory vector 재생이다. GLIM 합법 음절 공동분포와 확률질량 계약이 없다.

근본 구조:
  GLIM bit는 stored vector content로 대체 가능할 뿐 legal execution이 relation birth의 원인이 아니다.

형식:
  fast/slow separation은 명확하지만 total-state injectivity 하한을 깨지 않는다.

공학:
  모든 P hidden unit의 softmax와 N*P pattern coefficients를 계산·저장한다.
  P가 exponential이면 GPU 이식도 총비용 우위가 아니다.
```

## 실패사 환원

| EDEN 요소 | 상태 불변량 | 가장 가까운 계열 | 판정 |
|---|---|---|---|
| exponential static energy | pattern-overlap softmax | modern Hopfield/attention | vector associative memory |
| slow population | delayed previous attractor | phase memory/slow-fast recurrence | generic sequence transition |
| P hidden neurons | one slot per memory | slot/KV/ledger | relation-count growth |
| Xi pattern matrix | explicit content columns | matrix fast-weight/memory bank | content 장부 |
| circular successor | supplied slot order | sequence transition table | raw edge birth 없음 |

fast/slow energy dynamics 자체는 새 문헌 양성이지만 GLIM-P 상태대수로는 기존 associative-memory/slot 계열이다.

## 판정과 새 회계 관문

```text
맞음:
  EDEN은 slow modulation으로 안정적 attractor sequence transition을 만들고,
  visible feature neuron N 대비 O(gamma^N) memory capacity를 분석한다.

틀림:
  N-dimensional runtime state만으로 O(gamma^N)개의 arbitrary memory를 저장한다는 해석.
  그 지수 용량이 hidden neuron·synapse·pattern까지 센 total-storage 지수 용량이라는 해석.

미확인:
  memory pattern과 successor relation을 raw GLIM proper-part의 작은 shared law로 생성해
  Xi와 P hidden slots를 없앨 수 있는지.

판정:
  NO_NEW_HYPOTHESIS__EDEN_EXPONENTIAL_VISIBLE_CAPACITY_USES_ONE_HIDDEN_UNIT_PER_MEMORY_AND_EXPLICIT_PATTERN_MATRIX
```

이후 `초고용량`, `지수 용량`, `뇌식 분산기억` 후보는 다음을 모두 세기 전에는 새 상태 정리로 인정하지 않는다.

```text
total physical bits = visible state + hidden units + all synapses/patterns
                    + parameter precision + transition metadata + query side information
```

다음 비동형 입력은 **총 parameter/state bits에 대한** sub-ledger capacity 정리이면서, memory content와
successor edge를 raw next-loss로 공동 생성하고 witness 없는 selective Read를 제공해야 한다. 그전에는
EDEN 코드·CPU 실험·GPU 이식을 열지 않는다.
