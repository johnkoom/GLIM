# GLIM4-01 Residual Bit Boost 인과 감사

1M 시간분리 진단에서 order64 대비 TRUE `+0.126686 BPC`, SHUFFLE-TRUE `+0.120088`을
얻었다. 아직 generic base 재보정인지 GLIM raw bit 법칙인지 분리되지 않았다.

인과 감사는 기존 TRUE forest가 train에서 고른 128개 경계정렬 주소를 세 arm에 동일하게
고정한다. TRUE/빈도대 SHUFFLE/TOKEN 모두 앞 500K base, 뒤 500K residual, 독립
12.5K calibration/test 계약을 쓴다.

각 arm에서 다음을 같은 학습 자유도로 비교한다.

1. order64 base.
2. grammar-node별 base-logit-only boost.
3. base-logit + 128 raw GLIM bit boost.
4. 3번 모델은 고정한 채 test raw bit 전체를 grammar-node 안에서 순열.
5. 3번 모델은 고정한 채 `char_back>=4` 주소만 같은 방식으로 순열.

통과선은 TRUE gain `>=0.10 BPC`, full이 logit-only보다 `>=0.02`, raw 순열 손실
`>=0.02`와 CI95 양수, 먼 주소 순열 CI95 양수, SHUFFLE/TOKEN 절대 margin 각각
`>=0.10`이다. 통과해야만 sklearn 진단을 정수 Boolean GLIM 알고리즘으로 재구현한다.

