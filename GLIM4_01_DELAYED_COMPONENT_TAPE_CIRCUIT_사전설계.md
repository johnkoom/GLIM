# GLIM4-01 delayed component-tape circuit — 사전설계

## 질문

고정 64비트 역할 테이프가 실패한 원인이 GLIM 구조 신호의 부재가 아니라, 정확 64비트 키의 희소성과 포화였는가?

## 고정 알고리즘

- 봉인 order64 실행 비트 모델을 바닥으로 둔다.
- 각 실행 비트는 GLIM 문법 phase 63개 중 하나로만 공유한다.
- 초성·중성·종성의 **payload 비트만** 세 개의 지속 테이프로 흘린다.
- 현재 위치에서 직전 raw 64비트와 겹치는 비트는 쓰지 않는다. 65비트 이상 지난 payload만 far tape에 들어간다.
- far tape의 같은 역할 suffix 4/8/12/16비트를 직접 주소로 삼고, 정수 0/1 카운트를 짧은 주소에서 긴 주소로 순차 평활한다.
- base 확률은 고정 32구간과 semantic phase의 정수 카운트로 먼저 보정한다. far residual만 별도로 더한다.
- 임베딩·토큰 ID·은닉 벡터·외부 모델은 없다.

## 고정 시험

- base train 500K, circuit train 500K, calibration 12.5K, test 12.5K.
- TRUE / frequency-bin SHUFFLE / unconstrained TOKEN에 똑같은 64 phase × 69,904 주소 공간과 조회 4회를 준다.
- far 혼합계수는 `[0, .25, .5, .75, 1]`에서 calibration으로만 고른다.
- test far residual을 같은 phase 안에서 섞은 인과 대조를 둔다.

## 통과문

모두 만족해야 한다.

1. TRUE가 봉인 base보다 0.10 BPC 이상 개선.
2. far tape가 phase-only보다 0.01 BPC 이상 개선.
3. far shuffle 손실의 95% CI 하한이 0보다 큼.
4. 최종 TRUE가 SHUFFLE과 TOKEN보다 각각 0.10 BPC 이상 좋음.
5. 모든 far source가 order64 밖이며 모든 값이 finite.

실패하면 이 회로는 폐기하고 10M 이상으로 키우지 않는다.
