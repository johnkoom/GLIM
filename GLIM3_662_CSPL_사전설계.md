# GLIM3-662 Causal Streaming Partial-Key Ledger 사전설계

661은 calibration→test 고정 전이에 실패했다. 662는 test positions를 시간순으로 정렬하고,
각 위치에서 **먼저 예측·채점한 뒤** 실제 next token이 관측된 후에만 order0..3 문맥+
초·중·종 키를 갱신한다.

- 시작 장부는 calibration만 사용한다.
- train calibration 장부에서 tune 문자를 시간순 online 평가해 min-count·beta·mix를 고른다.
- test에서는 전체 calibration 장부로 시작하고 test target은 그 위치를 채점한 뒤에만 저장.
- TOKEN random row는 반복 글자의 exact-address online memory 역할을 하며, 빈도대 SHUFFLE은
  동일한 key 공유량 대조다.
- body·step0·positions·table SHA는 648 seed648101과 동일.

generic/ㅋ 각각 TRUE online gain `+0.05 BPC`, CI95 lower > 0, TOKEN/SHUFFLE 대비
`+0.03`, CI95 lower > 0일 때만 4배·3시드를 연다. 실패하면 659–662 부분주소 장부 축을
봉인한다.

