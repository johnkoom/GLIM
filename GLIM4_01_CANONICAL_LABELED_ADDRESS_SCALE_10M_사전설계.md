# GLIM4-01 canonical labeled-address 10M gate — 사전설계

- fresh 50K replication을 통과한 회로만 올린다.
- base 5M + residual 5M, base table `2^25`, phase 학습 표본 400K다.
- feature 정의, TRUE 고정 near 128열, phase 모델, 가중치 격자, control seed는 1M 원판과 동일하다.
- 아직 쓰지 않은 validation `[137.5K:150K]`를 calibration, `[150K:200K]` 50K를 최종 test로 봉인한다.
- 1M 게이트를 그대로 통과하고, 각 arm의 peak RSS와 시간을 기록해야 40M/실행 모델로 간다.
