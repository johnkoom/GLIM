# GLIM4-01 Multiscale Structural Residual Circuit 사전설계

두 인과 신호가 따로 확인됐다. 경계정렬 근거리 raw GLIM bit는 order64 잔차를 크게 줄였고,
64bit 밖의 부분주소 induction 장부는 순열 시 TRUE가 `0.065483 BPC` 악화됐다. 그러나 각각
단독으로는 TOKEN margin 또는 총 gain을 넘지 못했다.

새 회로는 결과 확률을 사후 혼합하지 않는다. grammar node별 한 residual Boolean tree가
다음 세 입력을 공동으로 읽는다.

1. 고정 order64 base logit.
2. 봉인된 train-only 경계정렬 raw GLIM 주소 128개(최근 구조 교정).
3. 완전 두 글자 일치를 제외하고 값 전체가 order64 밖에 있는 28개 구조 induction lane의
   주소 수·prefix 생존율·다음 raw-bit 장부 84개(장거리 호출).

TRUE가 골랐던 주소 열은 SHUFFLE/TOKEN에도 그대로 고정하고, 세 arm은 동일 tree·조회 예산을
쓴다. calibration/test는 독립이며 test에서 3번 열만 grammar node 안에서 순열한다.

통과선은 TRUE gain `>=0.10 BPC`, 근거리-only 회로보다 `>=0.01`, 장거리 열 순열 CI95 양수,
SHUFFLE/TOKEN margin 각각 `>=0.10`이다. 통과해도 sklearn은 용량 진단일 뿐이며 같은 법칙의
정수/Boolean 구현을 재현하기 전에는 규모 확대나 4-02 승격을 금지한다.

