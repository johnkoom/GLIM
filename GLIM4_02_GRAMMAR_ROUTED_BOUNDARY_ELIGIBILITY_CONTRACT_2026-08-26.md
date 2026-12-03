# GLIM4-02 Grammar-Routed Boundary Eligibility 봉인 계약

날짜: 2026-08-26  
상태: 합성 국소학습 검증 전

## 단일 가설

GLIM 실행문법의 선택상태 `q`는 다음 비트를 읽는 주소이면서 그 오차를 되돌려 보낼
정확한 주소이기도 하다. 문자 안에서는 고정 문법만 움직이고 장기상태는 멈춘다. 문자
경계에서만 관측된 `(q,b)` 사건 묶음을 한 번 커밋한다. 다음 문자 비트오차는 같은
`q`의 읽기 가중치를 거꾸로 통과해, 과거 커밋 때 남긴 국소 eligibility만 고친다.

이 구조가 surrogate-BPTT 없이도 먼 초성·중성을 기억하고 미관측 조합을 만들면,
PLSB의 합성 성공에서 남은 `credit + 두 시계` 구멍을 동시에 닫는다.

## 계산 구조

한 문자의 실행사건 집합을 `x_c in {0,1}^118`로 둔다. 각 칸은 정확히 `(q,b)` 한
쌍이며 문자 ID나 학습 임베딩이 아니다. 합법 11,185개 코드워드는 이 집합으로도 모두
서로 달라야 한다.

문자 `c`를 전부 관측한 경계에서만 장기상태를 한 번 갱신한다.

```text
u_c = a*u_(c-1) + W_x*x_c + W_r*z_(c-1) + d - z_(c-1)
z_c = H(u_c - 1)
r_c = rho*r_(c-1) + z_c
```

다음 문자의 선택비트는 관측 전에 읽는다.

```text
logit(q) = grammar_bias(q) + delta(q) + V[q] dot r_c
```

`q`는 이미 현재 문자 prefix를 나타내므로 장기상태는 문자 내부에서 갱신하지 않는다.
문자확률은 합법 prefix tree의 조건부 비트확률 곱이며 정확히 정규화된다.

## 국소 credit

비트오차를 `err = sigmoid(logit)-b`라 하면 현재 상태에 대한 정확한 순간 학습신호는
다음이다.

```text
L = sum_over_current_choices err(q) * V[q]
```

고정 랜덤 feedback이 아니라 실제 읽기 행 `V[q]`를 그대로 되돌린다. 각 연결은
forward 시간에만 다음 흔적을 유지한다.

```text
eps_c = (a - psi_c)*eps_(c-1) + presynaptic_c
e_c   = rho*e_(c-1) + psi_c*eps_c
Delta W = -eta * L * e_c
```

`psi`는 spike의 국소 surrogate slope다. recurrent loop의 비국소 Jacobian은 버리는
e-prop 근사지만, 문법주소와 순간 learning signal은 정확하다. 학습 메모리는
`O(E)`이고 문장길이와 무관하다. 학습 중 `.backward()`와 시간 펼침은 금지한다.

## 비중복 경계

- 기존 PLSB: 선택사건마다 상태를 갱신했고 전역 surrogate-BPTT로 학습했다.
- GLIM3-155: 정답 역할의 성공/실패 횟수를 exact-address 장부에 저장했다.
- AQGP/QOR: 출력 gradient나 logit만 구조적으로 보정했다.
- 일반 e-prop: 국소 흔적 원리는 차용한다. 이번 후보의 GLIM 고유 부분은 합법문법
  `q`의 reciprocal error route, `(q,b)` 고정 배선, 문자경계 macro clock의 결합이다.

따라서 일반 e-prop 자체를 새 발명이라고 주장하지 않는다.

## 단 한 번의 합성검증

부모 PLSB와 똑같은 `초성 A + 지연 + 중성 B -> 미관측 A/B 음절` split을 쓴다.

- `TRUE`: canonical GLIM, 모든 연결을 위 국소법으로 학습
- `SHUFFLE`: 길이완전일치 코드 전단사, 같은 국소법
- `FROZEN_BODY`: canonical GLIM, 몸통은 고정하고 읽기만 국소학습
- `RESET`: 학습된 TRUE를 목표 직전에 상태초기화하는 평가 절제

초기값, 표본순서, optimizer step, 파라미터 수는 일치시킨다. 하이퍼파라미터 순회는
하지 않는다.

## 선행 정확성 문턱

- 합법어 11,185 / 최소상태 240 / 선택상태 59
- `(q,b)` 사건집합 11,185개 전부 유일
- TRUE/SHUFFLE 선택길이 완전일치, 고정점 1% 이하
- 문자당 macro update 정확히 1회, 문자 내부 update 0회
- 현재 target bit가 logit에 들어가기 전 누출 0
- 수식 `L`과 autograd의 순간 state gradient 오차 1e-6 이하
- eligibility 저장량이 지연길이에 따라 늘지 않음
- 세 학습 팔 step-0 state 완전동일, 모든 값 finite

## 승격 문턱

전부 만족해야 한다.

- `SHUFFLE - TRUE >= 0.10` target BPC
- `RESET - TRUE >= 0.10` target BPC
- `FROZEN_BODY - TRUE >= 0.10` target BPC
- TRUE held-out target bit accuracy `>= 75%`
- 발화율 `0.5%..50%`
- 학습 `.backward()` 호출 0, 시간축 activation 저장 0
- strict reload metric 오차 `<= 1e-9`

실패하면 learning rate, 폭, decay를 바꿔 재시도하지 않는다. 실패 지점을 GLIM 전체
실패사와 다시 대조한다. 통과해도 자연어 모델 승격은 아니다. 자연 train-only에서
canonical GLIM의 적용질량 하한 `>=0.10 BPC`를 별도로 닫기 전 자연 GPU 학습은 금지한다.

## 주장 경계

통과가 뜻하는 것은 `GLIM 문법주소가 국소 장기 credit을 실제로 전달할 수 있음`뿐이다.
자연어 의미, Transformer/RWKV 우위, 신규성, 뉴로모픽 전력우위는 모두 별도 문제다.

## 계보

- `GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_LOCAL.py`
- `GLIM4_02_PLSB_POST_SYNTHETIC_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM3_155_FINITE_ELIGIBILITY_TRACE_BINDER.py`
- `GLIM3_643_ANNEALED_QUOTIENT_GRADIENT_LOCAL.py`
- Bellec et al., Nature Communications 2020, e-prop
