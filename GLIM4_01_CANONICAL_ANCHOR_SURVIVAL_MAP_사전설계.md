# GLIM4-01 Canonical Anchor Survival Map 사전설계

episode pointer의 성능은 컸지만 대조군도 같았다. 다음 모델을 더 만들기 전에, 9개 GLIM
부분주소 각각이 **후보를 하나만 열었을 때** 실제 다음 bitstream을 얼마나 오래 맞히는지
분리한다. 여러 후보 검증이나 base 보정은 넣지 않는다.

- 주소: 직전 단어 끝 1/2/3글자의 `초+중`, `중+종`, `초+종` 전체 부분경로 9개.
- 각 주소에서 exact 단어문맥이 아닌 가장 최근 후보 하나만 선택한다.
- source gap 64..262,144bit, 최근 4,096 word anchors, 생존 상한 256bit.
- 독립 진단 corpus `train[10M:10.5M]`; TRUE/SHUFFLE/TOKEN 동일 계약.
- 주소별 query 수, 평균 생존, 8/16/32/64bit 생존율, 8bit 이후 유효 예측량을 기록한다.

TRUE가 대조군보다 오래 사는 주소가 없으면 word-morphology anchor 축 자체를 닫는다.
있으면 그 주소만 다음 알고리즘의 사전고정 입력으로 쓴다. 이 진단 결과 자체로 승격하지 않는다.

