# GLIM4-01 Order64 Residual Bit Boost 진단

독립 boundary forest를 완성 뒤 섞는 방식은 calibration에서는 좋아졌지만 독립 test에서
TRUE `-0.031760 BPC`로 실패했다. 약한 모델을 사후 혼합하는 길은 닫는다.

이번 진단은 order64가 틀린 choice bit만 직접 학습한다. 1M 예산을 앞 500K order64 학습,
뒤 500K residual 학습으로 시간 분리한다. 입력은 문자 경계에 맞춘 최근 8개 GLIM 실행어의
raw bit와 order64 log-odds다. 기존 forest가 실제 선택한 bit 주소 중 train-only 상위 128개만
쓴다. grammar node별 작은 boosted Boolean tree를 학습하며, 추론 잎은 raw bit 질문과 상수
확률뿐이다. 별도 embedding·token state·외부 모델은 없다.

validation 25K를 12.5K calibration/test로 나누고 residual 혼합 weight를 calibration에서만
고른다. TRUE/SHUFFLE 동일 계약이다. TRUE test gain `>=0.01 BPC/char`, weight>0,
SHUFFLE보다 우위일 때만 순수 정수 Boolean 학습기로 재구현한다. 실패하면 tree 수나 깊이를
조정하지 않고 이 residual-tree 축을 닫는다.

