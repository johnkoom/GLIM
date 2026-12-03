# GLIM4-01 dilated local lookup 판정

날짜: 2026-09-03
판정: `SEALED_FAIL_DLL_LAG8`

가설: 새 표 없이 4-01 last-64 표를 8글자 전 스냅샷으로 한 번 더 읽고
지금 rolling 조회와 카운트 혼합한다. 학습 dilated 잔차가 10M에서 가중 0을
고른 것의 정수 확인이다.

400k smoke (`GLIM4_01_DLL_SMOKE_400K.json`):
TRUE local 5.995 → mix 10.399 (이득 −4.40). both-hit 0.57.
8글자 전 suffix의 다음비트 법칙은 지금 비트와 다른 분포라서 평균이 독을 탄다.

가중치 수리판·lag 변경은 열지 않는다.
