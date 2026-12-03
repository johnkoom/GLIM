# GLIM4-01 Structural Induction Residual Circuit 사전설계

최근 fixed-lag raw bit 잔차는 TRUE 신호를 확인했지만, `char_back 4~8`의 고정 위치는
장거리 값을 고르지 못했다. 반대로 64글자 부분주소 장부는 긴 값을 골랐지만 whole-character
bigram과 바로 섞어 일반 induction 이득에 묻혔다.

새 진단은 두 축을 합치지 않고 역할을 분리한다. order64는 그대로 바닥 확률을 만들고,
현재 앞 두 글자의 GLIM 초·중·종 부분주소와 맞는 과거 전이만 최근 64글자에서 찾는다.
완전한 두 글자 일치는 제외하며, 값 글자의 모든 bit가 order64 밖에 있을 때만 후보로 쓴다.
현재까지 생성된 GLIM prefix와 맞는 후보만 남겨 다음 raw bit의 0/1 장부를 만든다.

- 주소: 초, 중, 종, 이전종+현재초, 모음흐름, 초+중, 중+종의 7종.
- 거리: 3~8, 9~16, 17~32, 33~64글자의 4 lane.
- 값: 각 lane의 주소 수, 현재 prefix 생존율, 다음 raw bit log-odds.
- 학습: grammar node별 order64 residual Boolean-tree 진단. 원문 ID나 embedding은 입력하지 않는다.
- 인과: train/calibration/test 시간분리, test에서 구조장부 열을 grammar node 안에서 순열한다.
- 대조: TRUE, 빈도대 SHUFFLE, TOKEN에 동일 64글자·28 lane·tree/query 예산을 준다.

1M 통과선은 TRUE gain `>=0.10 BPC`, 동일 base-logit 재보정보다 `>=0.02`, 장부 순열
CI95 양수, SHUFFLE/TOKEN margin 각각 `>=0.10`이다. 이는 용량 탐색용 진단이며 통과해도
정수/Boolean 회로로 다시 구현하기 전에는 규모 확대나 4-02 승격을 금지한다.

