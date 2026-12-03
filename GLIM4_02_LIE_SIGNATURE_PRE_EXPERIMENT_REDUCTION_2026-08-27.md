# GLIM4-02 Lie/path-signature 사전 환원 감사

## 판정

`REJECT_BEFORE_CODE__KNOWN_ORDERED_TENSOR_RECURRENCE_WITH_STATE_EXPLOSION`

## 후보

GLIM 비트 사건을 경로 증분으로 보고, truncated signature 또는 log-signature를 누적해
긴 문맥의 순서 관계를 고정 크기 상태에 담는 안이다.

## 근본 환원

signature의 갱신은 본질적으로 아래 ordered tensor recurrence다.

```text
S1' = S1 + dx
S2' = S2 + S1 tensor dx + 1/2 dx tensor dx
S3' = S3 + S2 tensor dx + ...
```

따라서 이 후보는 새 GLIM 학습기관이 아니라 이미 검사한 KPS/TAPES/학습 tensor
state 계열의 수학적으로 정돈된 형태다. Chen 결합은 구간 합성을 정확히 해 주지만,
어떤 과거 관계가 다음 글자에 필요한지는 선택하거나 학습하지 않는다.

## GLIM에서의 추가 문제

- 단일 0/1 축으로 보면 1차원 signature는 순서 정보를 거의 잃는다.
- 순서를 살리려면 비트 위치/초중종 역할을 별도 채널로 만들어야 한다.
- 58채널 log-signature는 자유 Lie 차원만 해도 1차 `58`, 2차 `1,653`,
  3차 `65,018`로 급증한다.
- 이를 작은 상태로 sketch하면 다시 generic vector/tensor 압축이 되고 canonical
  GLIM 구조가 우월하다는 보장이 없다.

## 기존 실패와의 직접 대조

- KPS: generic tensor recurrence 이득은 컸지만 TOKEN이 TRUE보다 `0.016336 BPC` 우수.
- TAPES: 실제 초중종 작용자를 학습해도 TOKEN이 TRUE보다 `0.005353 BPC` 우수.
- tensor lift는 11,172 음절을 구별할 rank는 만들었지만 예측 성능을 증명하지 않았다.

즉 signature는 **순서를 저장하는 형식**일 뿐, 실패 원인인 예측적 관계 선택과
canonical GLIM 소유권을 해결하지 않는다.

## 결정

코드 작성, synthetic, GPU 실행 모두 금지한다. 다음 후보는 상태 크기가 문맥 길이에
따라 늘지 않으면서, 과거 관계의 생성·유지·삭제를 예측오차로 학습하고, TRUE가 동일
정보량의 SHUFFLE/TOKEN보다 이기는 원리를 먼저 증명해야 한다.

## 근거

- `GLIM3_700_KPS_FUSED_CUDA_판정.md`
- `GLIM3_701_TAPES_판정.md`
- `GLIM3_619_GLIM58_LEGAL_TENSOR_LIFT_AUDIT.py`
- Morrill et al., Neural Rough Differential Equations for Long Time Series
- Toth and Oberhauser, Bayesian Learning from Sequential Data using Gaussian Processes with Signature Covariances

