# GLIM3-659 Partial-Address Trust Ledger 사전설계

658은 target-free confidence 특징이 새 문자로 일반화하지 않음을 보였다. 659는
관측된 calibration 후속 손실을 58비트의 초성 21·중성 14·종성 23비트 부분키별로
누적하고, 처음 보는 test 글자의 세 부분키가 가리키는 alpha 손실 평균으로 alpha를
고른다.

- 648 seed648101 cache·schedule·positions·table SHA 동일.
- calibration 문자를 ledger-train/ledger-tune으로 분리해 pseudo-count 하나만 고른다.
- tune 뒤 전체 calibration으로 장부를 다시 만들고 test에서는 동결한다.
- test target·test 문자 통계·현재 출력 confidence·후속 정보는 선택에 쓰지 않는다.
- TRUE/TOKEN/빈도대 SHUFFLE 모두 같은 세 블록·alpha·smoothing 자유도를 쓴다.
- test 문자는 calibration 문자와 0개 겹치며, 전이는 오직 부분키 공유로만 일어난다.

generic/ㅋ 각각 global 648 대비 TRUE `+0.05 BPC`, CI95 lower > 0, TOKEN/SHUFFLE
대비 `+0.03`, CI95 lower > 0일 때만 4배·3시드를 연다. 실패하면 고정 부분키 신뢰장부를
닫고 causal online 후속기억처럼 시간축이 있는 장부만 남긴다.

