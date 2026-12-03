# GLIM3-663 Compositional Cold-start Identity Consolidation 사전설계

648은 unseen input의 첫 예측에서 TRUE GLIM 조합이 TOKEN/SHUFFLE을 이겼고, 662는
관측 누적 뒤 exact TOKEN memory가 GLIM 부분키보다 강함을 보였다. 663은 두 구간을
역할 분리한다.

- cold start body는 648의 TRUE/TOKEN/SHUFFLE global alpha를 그대로 쓴다.
- online memory key는 GLIM 비트가 아닌 `(raw current token ID, remapped context suffix)`.
- memory target probability와 handoff 정책은 세 팔에 **완전히 동일**하다.
- calibration tune에서 세 팔 평균 BPC로 min-count·beta·mix 하나를 공동 선택한다.
- test는 시간순 `predict -> score -> observe -> update`; 미래 target 사용 금지.

각 generic/ㅋ에서 TRUE combined가 TRUE body보다 `+0.50 BPC` 이상 개선되고 CI가
양수이며, 동일 exact-memory TOKEN/SHUFFLE combined보다 `+0.03 BPC` 이상 낮고 paired
CI가 양수일 때만 4배·3시드를 연다. exposure 0, 1–3, 4+ 구간을 별도 감사한다.

