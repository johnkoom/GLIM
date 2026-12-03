# GLIM4-P 논문 영감 비트-native 후보 재감사

> 후속 이론판정: `GLIM4_P_RPC_THEORY_GATE_POST_AUDIT_2026-08-29.md`에서
> `BLOCKED_NO_MECHANISM`; 알려진 PC 연산으로 수리하면 `BLOCKED_REPEAT`로 닫혔다.

작성일: 2026-08-29  
조사 기준일: 2026-08-29  

```text
PAPER_SEARCH = DONE
PAPER_DERIVED_CANDIDATES = 3
SURVIVING_SEED = NONE_AFTER_THEORY_GATE
NOVELTY = UNVERIFIED
MECHANISM = PROVISIONAL
EXPERIMENT = BLOCKED_NO_MECHANISM
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
```

## 1. 질문과 고정 경계

목표는 논문 구현을 복사하는 것이 아니다. 서로 다른 논문에서 확인된 원리와 실패 경계를
결합해 다음 조건을 만족하는 새 `GLIM-P` 상태대수를 찾는 것이다.

1. GLIM choice bit를 문자 embedding이나 dense hidden vector로 투영하지 않는다.
2. 각 bit는 회로의 literal, 조건, gate 또는 합법 전이로 계속 추적 가능해야 한다.
3. 문맥 관계를 corpus-growing table, suffix ledger, cache row로 저장하지 않는다.
4. `GLIM-C`는 가역 compile/parse와 합법 출력만 소유하고, 의미 예측은 `GLIM-P`가 소유한다.
5. 과거 Boolean RNN, CTW, WFA/PSR, SNN, HDC/VSA, register, clause, fast-weight의 이름만
   바꾼 후보는 폐기한다.
6. Transformer 승리, 속도, 전력 우위는 각각 실측 전까지 주장하지 않는다.

여기서 `무벡터`는 **GLIM bit가 dense 의미좌표로 녹아 없어지지 않는다**는 뜻으로 고정한다.
회로 노드의 스칼라 확률들을 구현상 배열에 담는 것까지 금지하면 어떤 유한상태 계산도
배열로 표시할 수 있으므로 검증 가능한 공학 조건이 되지 않는다.

## 2. 과거 성공 원인에서 가져올 것

과거 GLIM에서 실제로 보존할 성공 원인은 다음이다.

- canonical program은 가역적이고 prefix-free하게 실행할 수 있다.
- 강제 전이와 합법 분기 정규화는 정확한 compiler 이득이다.
- 부분자모와 미관측 글자를 조립하는 open-world 인터페이스가 가능하다.
- generic predictor의 품질 향상은 GLIM 의미법칙이 아니라 predictor의 성과로 분리할 수 있다.

가져오면 안 되는 확대해석은 다음이다.

- 글자 내부 구조가 문장 의미관계의 주소라는 가정.
- 이진 gate나 spike를 썼다는 사실 자체가 새 사고기관이라는 주장.
- legal-output 이득을 일반 예측 BPC 이득으로 계산하는 것.
- 정확 조회를 일반화나 의미 이해로 바꾸어 부르는 것.

따라서 새 씨앗은 `GLIM 형식이 의미를 이미 담는다`가 아니라, `GLIM bit를 소실시키지 않는
일반 예측기관을 만들 수 있는가`를 묻는다.

## 3. 1차 논문 지도

### 3.1 확률회로

1. **The Expressivity Boundary of Probabilistic Circuits: A Comparison with Large Language Models**  
   https://arxiv.org/abs/2605.12940
   - 확률회로는 정확 추론이 가능하지만 autoregressive LM에서 Transformer보다 뒤처진다.
   - 확률공간 convex mixture는 날카로운 언어분포를 표현하기 어렵고, logit-space 출력이
     이 간격을 상당히 줄였다.
   - structured-decomposable PC는 자신의 고정 vtree와 맞는 partition에서는 높은 separation
     rank를 낼 수 있지만, 관계 topology가 문맥마다 달라지면 급격히 약해진다.
   - non-structured decomposable PC가 더 강하지만 효율적 최적화는 열린 문제다.

2. **Restructuring Tractable Probabilistic Circuits**  
   https://proceedings.mlr.press/v258/zhang25f.html
   - 같은 확률함수를 목표 vtree에 맞게 재구조화하는 문제를 정의했다.
   - 서로 다른 vtree의 회로를 곱하는 다항시간 알고리즘과 구조 보존 depth reduction을
     제시했다.
   - `고정 routing`을 그대로 두지 않고 inference 때 구조를 바꾼다는 원리를 준다.

3. **Compositional Probabilistic and Causal Inference using Tractable Circuit Models**  
   https://proceedings.mlr.press/v206/wang23o.html
   - md-vtree 조건 아래 marginalization, multiplication, reciprocal의 합성을 다룬다.
   - GLIM block의 `Compose`를 말이 아니라 회로 연산으로 쓸 수 있는 근거다.

4. **Dynamic Sum Product Networks for Tractable Inference on Sequence Data**  
   https://proceedings.mlr.press/v52/melibari16.html
   - 반복 template과 interface node로 가변 길이 sequence를 처리한다.
   - 추론은 회로 크기에 선형이지만 고정 recurrent template이라는 한계가 있다.

5. **Online Structure Learning for Feed-Forward and Recurrent Sum-Product Networks**  
   https://proceedings.neurips.cc/paper/2018/hash/66121d1f782d29b62a286909165517bc-Abstract.html
   - recurrent SPN 구조를 online으로 확장·축소하는 계열이 이미 존재한다.
   - 따라서 `동적 확률회로`라는 말만으로는 새 발명이 아니다.

### 3.2 Boolean 순환회로

6. **Recurrent Deep Differentiable Logic Gate Networks**  
   https://arxiv.org/abs/2508.06097
   - 순환 Boolean gate network로 seq2seq 학습과 이산 inference가 가능함을 보였다.
   - WMT14 EN-DE에서 5.00 BLEU로 GRU 5.41에 접근했지만 넘지는 못했다.
   - bit-only 실행 가능성의 증거이지 관계 binding이나 Transformer 승리의 증거는 아니다.

7. **Self-Organising Digital Circuits**  
   https://arxiv.org/abs/2608.02606
   - LUT 회로가 손상에 따라 기능을 재배선하는 원리는 흥미롭다.
   - 그러나 회로를 구성하는 controller가 topology-masked Transformer다. 이를 그대로 쓰면
     무벡터 GLIM-P가 아니라 Transformer가 Boolean 외피를 조종하는 구조다.

### 3.3 이름 결합과 관계 규칙

8. **Nominal Automata with Name Binding**  
   https://arxiv.org/abs/1603.01455
   - 무한 이름공간을 alpha-equivalence와 orbit-finite 상태로 몫내는 명시적 binding 원리를 준다.
   - 다만 동시에 살아 있는 독립 이름 수가 늘면 register/support도 필요하다.

9. **A Relational Tsetlin Machine with Applications to Natural Language Understanding**  
   https://arxiv.org/abs/2102.10952
   - finite-state clause learner와 first-order Horn clause를 결합했다.
   - closed-domain QA에서는 compact rule base를 보였지만, 이미 구조화된 관계표현을 입력으로
     사용하며 raw GLIM bitstream에서 일반 의미를 발견한 결과가 아니다.

## 4. 논문에서 얻은 핵심 합성

논문들이 함께 말하는 것은 다음이다.

```text
Boolean recurrence alone        -> bit 실행은 되지만 관계 불확실성 표현이 약함
고정 probabilistic circuit      -> 정확 추론은 되지만 문맥별 관계 topology 변화에 약함
online circuit growth           -> 적응은 되지만 구조가 데이터와 함께 자라면 장부가 됨
Transformer-controlled circuit  -> 회로는 bit여도 사고기관은 Transformer로 남음
nominal/register binding        -> binding은 되지만 동시 관계 수만큼 support가 필요함
```

유일하게 바로 닫히지 않은 질문은 이것이다.

```text
확률분포를 dense point vector가 아니라 bounded Boolean probability circuit로 유지하고,
문맥마다 달라지는 dependency topology를 회로 크기를 늘리지 않은 채 재결합할 수 있는가?
```

## 5. 후보 1 — GLIM4-P/RPC

가칭: **Reassociative Predictive Circuit**.

### 5.1 새 상태 불변량

```text
같은 predictive probability law를 여러 vtree 결합형으로 재표현해도
다음 합법 GLIM branch의 조건부 확률은 변하지 않는다.
```

RNN/RWKV/SSM은 한 point state를 갱신한다. 고정 PC는 한 factorization topology를 유지한다.
RPC가 새로워지려면 **bounded runtime reassociation**이 확률법칙을 보존하면서 문맥별
dependency cut를 바꾸어야 한다. 단순 PC ensemble이나 gate mixture로 환원되면 실패다.

### 5.2 여섯 메커니즘

기호:

- `Q_t`: 고정 최대 `K` node의 Boolean probabilistic circuit.
- `V_t`: 허용된 유한 vtree rewrite 상태.
- `g_t`: GLIM-C의 합법 grammar state.
- `phi_theta(x, g)`: 관측 choice bit `x`가 literal로 남는 학습 factor.
- `R_V`: 확률법칙을 보존하는 vtree restructuring.
- `Marg`: 오래된 interface variable의 정확 marginalization.
- `Proj_K`: 최대 `K` node로 제한하는 명시적 근사. 숨은 row 추가 금지.

```text
State:
  S_t = (Q_t, V_t, g_t)

Write(bit x_t):
  Q_(t+1) = Proj_K[ Marg_old( R_(V_t -> V_(t+1))
                               (Q_t * phi_theta(x_t, g_t)) ) ]

Compose(A, B):
  Q_(A o B) = Proj_K[ Marg_interface( R(Q_A) * R(Q_B) ) ]

Read(legal branch b):
  score(b) = log Z( Q_t * phi_theta(b, g_t) )
  p(b) = exp(score(b)) / sum_(c in Legal(g_t)) exp(score(c))

Credit:
  parameter credit = exact conditional NLL circuit flow
  rewrite credit   = same-state counterfactual loss delta before/after a legal rotation
  external Transformer controller = forbidden

LegalOutput:
  b must be in Legal(g_t); forced GLIM-C transitions have probability 1.
```

### 5.3 GLIM bit가 사라지지 않는 이유

- 입력 choice는 lookup ID나 dense embedding으로 바뀌지 않고 `phi_theta`의 Boolean literal로
  조건화된다.
- 다음 출력도 문자 softmax가 아니라 현재 GLIM grammar의 합법 branch circuit을 직접 읽는다.
- 회로 trace에서 어떤 input literal과 gate가 어떤 branch score에 기여했는지 추적 가능해야 한다.
- scalar log-mass는 확률계산값이지 글림 문자를 대체하는 dense 의미좌표가 아니다.

### 5.4 과거 계열 환원 카드

```text
가장 가까운 기존 계열:
  recurrent/dynamic SPN
  online recurrent SPN structure learning
  vtree restructuring probabilistic circuit
  Boolean recurrent logic gate network

그대로 같은 점:
  유한 circuit state, 반복 interface, exact/tractable marginal inference.

살아남으려면 필요한 비동형 차이:
  데이터와 함께 node를 추가하지 않는 bounded reassociation.
  같은 확률법칙을 보존하면서 dependency topology만 바꾸는 runtime invariant.
  GLIM choice literal의 end-to-end lineage.
  logit-space legal-branch readout.

코드 전 반례:
  bounded reassociation이 결국 고정된 m개 PC mixture와 동형이면 BLOCKED_REPEAT.
  exact 보존을 위해 K가 context/treewidth와 함께 자라면 BLOCKED_LEDGER.
  Proj_K 뒤 장거리 query 정보가 static PC보다 개선되지 않으면 BLOCKED_NO_MECHANISM.
```

### 5.5 현재 판정

이 후보는 최신 PC 논문이 지목한 두 병목인 `확률공간 출력`과 `고정 routing`을 각각
`logit readout`과 `reassociation`으로 직접 겨냥한다. 그래서 임의 조합보다는 낫다.

그러나 다음이 아직 없다.

1. bounded reassociation이 static mixture보다 엄밀히 강하다는 분리 정리.
2. exact restructure 후 circuit size가 context와 함께 커지지 않는다는 상한.
3. 자연언어에서 얻는 품질이 projection 손실보다 크다는 증거.
4. recurrent SPN과 다른 발명이라는 충분한 선행기술 조사.

이것이 1차 조사 시점의 보류 사유였다. 후속 `RPC-SEPARATION` 감사에서 exact
reassociation은 예측함수를 바꾸지 않고, 현재 식에는 주소-내용 Write와 query Read가
없음이 확인됐다. 현재 판정은 `BLOCKED_NO_MECHANISM`이다.

## 6. 후보 2 — Nominal Horn GLIM Circuit

```text
State:       orbit-finite control + active name registers + learned Horn clauses
Write:       새 referent를 alpha-equivalence class에 bind
Compose:     clause unification과 scope composition
Read:        query 이름과 unify되는 clause firing
Credit:      next-loss를 줄인 clause include/exclude automata update
LegalOutput: GLIM-C branch mask
```

- nominal automata는 이름 바꿔쓰기를 압축하지만 동시에 필요한 독립 referent를 없애지 않는다.
- Tsetlin/Horn은 clause law를 배우지만 자연자료의 reusable canonical law mass가 이미 작았다.
- 저장소의 nominal ledger, clause selector, boosted Boolean relation law와 같은 상태대수다.

판정: `BLOCKED_REPEAT`.

## 7. 후보 3 — Self-Rewriting Recurrent LUT GLIM

```text
State:       bounded LUT gate graph + recurrent Boolean cells
Write:       GLIM bit를 gate input으로 주입하고 local LUT를 rewrite
Compose:     subcircuit wiring composition
Read:        output gate의 legal branch bits
Credit:      local damage/prediction error에 따른 LUT search
LegalOutput: GLIM-C branch mask
```

- 외부 Transformer controller를 쓰면 조건 위반이다.
- controller를 없애면 기존 recurrent Boolean circuit, cellular automaton, reversible binary field와
  같은 계열로 돌아가며 binding/query가 새로 생기지 않는다.
- topology를 context마다 추가하면 graph ledger가 된다.

판정: `BLOCKED_REPEAT`.

## 8. 언어학·수학·공학 판정

### 언어학

- 형태, 구문, 담화 의존성은 같은 고정 partition으로 정렬되지 않는다.
- 이 이질성은 adaptive topology 발상의 동기다.
- 그러나 초성·중성·종성 자체가 담화 dependency topology를 알려준다는 증거는 없다.
- 따라서 routing은 GLIM 자모 의미론이 아니라 일반 예측 loss에서 배워야 한다.

### 수학

- PC restructuring은 `Compose`와 확률법칙 보존의 실제 도구를 준다.
- 가장 큰 미해결점은 `고정 K`, `정확성`, `이질적 topology 표현력` 셋을 동시에 만족하는가다.
- 셋을 만족하지 못하면 각각 fixed finite-state collision, circuit growth, approximation loss 중 하나다.

### 공학

- bit literal과 Boolean gate는 FPGA/ASIC에 맞을 가능성이 있지만 현재 RTX에서 빠르다는 뜻은 아니다.
- irregular DAG, node restructuring, scalar log-sum-exp는 GPU에서 pointer traffic과 launch overhead가
  커질 수 있다.
- 품질 통과 전에는 FPGA, 속도, 전력 이득을 주장하지 않는다.

## 9. 코드 전에 필요한 단 하나의 이론 gate

다음 명제를 먼저 증명하거나 손으로 반증해야 한다.

```text
RPC-SEPARATION:
문맥에 따라 m개의 dependency partition이 교대하는 sequence family가 존재하여,
단일 fixed-vtree structured PC는 같은 조건부 분포를 표현하는 데 초다항 크기가 필요하지만,
고정 K의 local reassociation rule과 O(log m) topology state를 가진 RPC는
runtime row 추가 없이 다항 크기로 표현한다.
```

이 명제가 거짓이거나 RPC가 단순 `m개 PC mixture + selector`로 변환되면 후보를 닫는다.
참이어도 자연언어와 GLIM bit에서 그 family의 질량이 충분한지는 별도 자연자료 gate다.

## 10. 재개 조건

실험을 열기 전에 모두 필요하다.

1. `RPC-SEPARATION`의 증명 초안 또는 명백한 유한 반례.
2. recurrent SPN, online SPN, dynamic vtree SDD와 비동형인 연산 한 줄.
3. `Proj_K`가 숨은 cache/table이 아님을 보이는 고정 메모리 상한.
4. input choice에서 output branch까지 dense projection 없는 lineage 계약.
5. natural held-out에서 static PC, matched SHUFFLE/TOKEN, matched Transformer를 함께 비교하는
   사전등록 문턱.
6. 그 뒤 사용자의 새 실행 승인.

## 11. 최종 판정

```text
맞음:
  논문에서 새 발명 씨앗을 얻는 방향은 가능하다.
  GLIM bit를 literal로 끝까지 보존하는 predictor도 형식적으로 정의할 수 있다.

틀림:
  Boolean/SNN/확률회로라는 재료만 섞으면 자동으로 새 알고리즘이 된다는 주장.
  현재 씨앗이 Transformer를 이길 가능성이 높다고 말하는 것.

후속 확인:
  bounded exact reassociation은 일반적으로 성립하지 않는다.
  유한 topology selector는 decomposable/recurrent PC로 환원된다.

현재 행동:
  GLIM4-P/RPC를 BLOCKED_NO_MECHANISM으로 닫는다.
  나머지 두 후보는 BLOCKED_REPEAT로 닫는다.
  이론 gate 전에는 코드, 학습, GPU를 실행하지 않는다.
```
