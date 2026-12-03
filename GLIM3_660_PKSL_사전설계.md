# GLIM3-660 Partial-Key Successor Logit Ledger 사전설계

659에서 ㅋ 부분주소는 SHUFFLE보다 `+0.07591 BPC`의 소유 신호가 있었지만 alpha
신뢰도 전이는 절대 이득이 작았다. 660은 calibration에서 관측된 **실제 다음 글자
분포**를 초성 21·중성 14·종성 23비트 키별로 저장하고, 새 글자의 공유 키로 조회한다.

- 장부 값은 key별 next-token count이며 히든에 주입하지 않는다.
- body 확률과 Dirichlet-smoothed memory 확률을 최종 joint probability에서만 섞는다.
- calibration 문자를 ledger-train/ledger-tune으로 분리해 smoothing과 mix를 고른다.
- tune 후 전체 calibration으로 장부를 재작성하고 test 전에 동결한다.
- test target·test 문자 통계·외부 모델/weight/embedding/teacher는 사용하지 않는다.
- TRUE/TOKEN/빈도대 SHUFFLE는 같은 block·storage rule·후보 자유도를 받는다.

generic/ㅋ 각각 body 대비 TRUE `+0.05 BPC`, CI95 lower > 0, TOKEN/SHUFFLE 대비
`+0.03`, CI95 lower > 0일 때만 4배·3시드를 연다. 실패하면 고정 calibration successor
ledger를 닫고 causal streaming ledger나 더 긴 부분문맥 키로 넘어간다.

