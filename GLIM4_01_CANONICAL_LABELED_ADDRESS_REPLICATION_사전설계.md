# GLIM4-01 canonical labeled-address fresh replication — 사전설계

- 원판 알고리즘·모델·가중치 격자·학습 500K+500K를 한 글자도 바꾸지 않는다.
- 원판과 앞선 replication이 쓰지 않은 validation `[75K:87.5K]`만 calibration, `[87.5K:137.5K]` 50K만 test로 쓴다.
- TRUE / SHUFFLE / TOKEN 코드는 원판 seed와 동일하다.
- 원판 게이트를 그대로 적용한다. 하나라도 실패하면 scale 금지다.
