# GLIM3-657 Selective OOV Composition Router Oracle 판정

## 결론

**PASS — target-free selective router 연구를 연다.**

- 648 seed648101의 cache·schedule·positions·TRUE/TOKEN/SHUFFLE table SHA 전부 일치.
- generic TRUE oracle headroom `+0.43978 BPC`, CI95 `[+0.41377,+0.46476]`.
- ㅋ TRUE oracle headroom `+0.49577 BPC`, CI95 `[+0.46821,+0.52434]`.
- TRUE oracle gain 소유권은 generic TOKEN/SHUFFLE 대비 `+0.38641/+0.38744`,
  ㅋ에서 `+0.29614/+0.18395`; 네 CI95 모두 양수.
- step0·endpoint 오차 0, heldout raw ID 0, 세 팔 225,216 params, finite.

다만 oracle은 test target loss를 보고 occurrence별 alpha를 골랐으므로 배포 불가다.
이는 알고리즘 승리가 아니라 648의 target-free 선택기가 회수할 수 있는 큰 상한의 증거다.
generic/ㅋ 모두 alpha 0과 1에 질량이 커서 평균 scalar보다 선택형 조립이 맞다.

다음 658은 test target 없이 UNK/raw 예측의 불일치와 입력측 정보만으로 alpha를 고르고,
637의 count/entropy memory router 재탕은 금지한다.

코드 SHA256: `2490ca2e0d63a5e096b8cedf07be25fbf53adbd27d0a39817899091cdf81c5dd`.
