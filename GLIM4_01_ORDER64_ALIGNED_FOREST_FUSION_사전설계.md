# GLIM4-01 Order64 + Aligned Forest Fusion 진단

새 모델을 만들기 전에 이미 봉인된 1M boundary-aligned GLIM Boolean forest가 강한 order64
몸통에 보완 신호를 주는지 검사한다. forest 단독 성능이 아니라 같은 choice bit에서
order64 probability와 forest probability를 섞는다.

- 기존 1M forest와 학습 split은 변경하지 않는다.
- 독립 validation 25K를 12.5K calibration / 12.5K test로 나눈다.
- probability weight `[0,.0625,.125,.25,.5,1]`를 calibration에서 고정한다.
- TRUE와 기존 SHUFFLE forest에 같은 절차를 적용한다.
- TRUE test gain이 `>=0.01 BPC/char`, weight>0, SHUFFLE이 TRUE보다 나쁘면
  order64 residual Boolean learner를 새로 설계할 근거로 인정한다.
- 실패하면 forest 확대·깊이 조정·10M 재학습을 하지 않는다.

