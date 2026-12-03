# GLIM4-02 불확실성-운반 관계필터 사전 환원 감사

작성일: 2026-08-27  
판정: `REJECT_BEFORE_CODE__KALMAN_ON_KRONECKER_TRANSPORT`

## 후보

GTRS의 주소-내용 행렬을 한 점으로 저장하지 않고 평균 `M`과 불확실성 `P`를 함께
운반한다. 새 증거는 예측오차가 크고 아직 불확실한 방향에만 강하게 쓰고, 이미 확실한
관계는 덜 덮어쓴다.

## 여섯 식

행렬을 `x = vec(M)`으로 펴고 GTRS의 좌우 운반을

```text
A_t = R_t^T kron L_t
```

로 쓰면 후보 전체는 다음이다.

```text
State:   (mu_t, P_t)
Predict: mu^- = A_t mu_(t-1),  P^- = A_t P_(t-1) A_t^T + Q
Write:   K = P^- C^T (C P^- C^T + V)^-1
         mu_t = mu^- + K(y - C mu^-)
         P_t  = (I - K C)P^-
Compose: A_(A++B) = A_B A_A, information evidence adds after frame transport
Read:    value(q) = C_q mu_t
Credit:  innovation y - C mu^- and posterior covariance
Legal:   value(q) drives the exact 11,172-leaf GLIM prefix-chain joint distribution
```

## 치명적 환원

이 식은 새 predictive-state 대수가 아니라 time-varying linear-Gaussian state-space model의
Kalman filter다. GTRS 좌우 운반은 vectorize하면 Kronecker 전이행렬 하나가 되고,
불확실성 write는 Bayesian linear regression/RLS다.

- covariance를 매번 초기화하거나 diagonal로 자르면 Delta rule/Bayesian Layer 축이다.
- 좌우 운반의 block scan은 SHiPPO 축이다.
- full covariance를 유지하면 관계행렬 차원이 `d^2`일 때 `P`가 `d^4`로 커진다.
- Kronecker/diagonal/low-rank로 줄이면 계산은 가능하지만 버린 상관이 바로 collision
  불확실성이므로 새 exact invariant가 남지 않는다.

## GLIM 소유권 감사

`L_t/R_t`를 canonical GLIM 표면비트로 고정하면 GAST/GTRS 자연감사의 실패를 반복한다.
이를 학습하면 좋은 generic transition learner일 수 있으나 GLIM이 semantic relation을
추가한 것은 아니다. legal decoder는 출력 합법성을 보장할 뿐 query 정보는 만들지 않는다.

## 결정

코드·합성·GPU를 열지 않는다. Bayesian uncertainty는 향후 generic baseline으로는 가치가
있지만 현재 목표의 새 상태 불변량이 아니다. 다음 후보는 posterior 표현을 바꾸는 것이
아니라, 같은 제한 메모리에서 **어떤 관계를 보존할지**를 기존 attention/fast-weight/table과
다른 방식으로 결정해야 한다.

## 문헌 경계

- Memory by Design: Probabilistic Sequence Layers, arXiv:2605.31163.
- SHiPPO, arXiv:2607.03055.
- Simple linear attention language models balance the recall-throughput tradeoff, ICML 2024.

