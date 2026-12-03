# GLIM4-P 연속 이론탐색 56차 — 고정 알파벳 회로 모사 상한

작성일: 2026-08-29  
상태: `NO_ASYMPTOTIC_CIRCUIT_SEPARATION_FROM_REVERSIBLE_CODE_ALONE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_56
```

## 질문

52차에서 남은 마지막 입구 A, 즉 canonical GLIM residual update가 token predictor보다
점근적으로 더 작은 Boolean circuit가 될 수 있는지를 부호 자체의 효과로 증명할 수 있는가?

## 모사 정리

한글 합법 알파벳 `Sigma`는 고정 유한집합이고 canonical GLIM compiler `phi`와 decoder
`psi`는 corpus 길이와 model 크기에 무관한 고정 회로다. 최대 GLIM code length를 `L`이라 하자.

GLIM bit마다 공유 전이회로 `U`를 실행하는 임의 predictor `A`가 있으면 token predictor `B`는
각 문자에서 다음을 실행할 수 있다.

```text
B(x_t):
  c = phi(x_t)
  for b in c: state = U(state, b)
```

따라서

```text
parameter circuit size(B) <= size(A) + constant compiler
runtime(B per character) <= L * runtime(A per bit) + constant
```

이다. 반대 방향도 decoder를 앞에 붙이면 같은 선형·상수배 overhead로 모사된다. 즉 고정
한글 알파벳의 가역 재부호화만으로 문맥길이 `n`에 대한 회로복잡도 class는 달라지지 않는다.

## 의미

```text
GLIM direct bits can change:
  constant factors
  optimization bias
  parameter sharing
  OOV behavior
  legal-output cost

GLIM reversible code alone cannot change:
  asymptotic predictive circuit class
  information required for arbitrary relations
  exact boundary predictive rank
```

GLIM 회로가 작은 Transformer를 유한 규모에서 이기는 것은 논리적으로 가능하다. 그러나 그
승리원인은 `Transformer보다 좋은 새 update law` 또는 실제 bit hardware 상수여야 하며, 단순히
토큰을 GLIM으로 다시 썼기 때문이라고 귀속할 수 없다. token model도 동일 compiler와 update를
내부 실행할 수 있다.

## 근본·형식·공학 카드

- 근본 구조: GLIM literal과 prefix-free compiler는 그대로 보존된다.
- 형식 계약: 가역성 때문에 양방향 모사가 정확하다.
- 공학 경로: 상수배는 실제 CPU/FPGA/ASIC에서만 측정 가능하다.
- generic 부분: 예측 update law 전체.
- GLIM 고유분: 동일 update에서 TRUE가 SHUFFLE/TOKEN보다 주는 유한표본 bias.
- 미확인 주장: 현재 RTX에서 hard logic가 dense Transformer보다 빠르거나 전력이 낮다는 주장.

## 기존 Boolean 후보 판정과 결합

- recurrent logic gate/CA는 학습 가능하지만 binding/query가 없다.
- BDD/Tsetlin/Boolean law는 자연 canonical 고유질량이 작았다.
- 고정 Boolean state에 임의 관계를 넣는 정보하한은 그대로다.
- 회로 topology를 문맥과 함께 키우면 graph/ledger다.

따라서 A도 `부호 자체가 만드는 점근적 상태·회로 우위`라는 형태로는 닫힌다.

## 남는 정직한 연구문

```text
same generic update law가 아니라,
GLIM literal의 partial composition에만 정의되는 새 update law U가 존재하며,
그 U가 큰 자연 질량의 nonlocal relation을 matched controls보다 잘 예측하는가?
```

이 질문은 부호 이득이 아니라 **새 관계학습법 발명** 문제로 돌아간다. 새 문헌은 회로·SNN·
확률 표현 이름이 아니라, address-value binding과 inverse query를 next-loss에서 함께 배우는
실제 연산이 있는 경우만 후보로 연다.

## 내부 근거

- `GLIM4_02_COMPILER_SIMULATION_BOUND_AND_GOAL_BLOCKER_2026-08-27.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE52_BOUNDARY_HANKEL_RANK_INVARIANCE_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE55_RECURRENT_LOGIC_GATE_UPDATE_AUDIT_2026-08-29.md`
