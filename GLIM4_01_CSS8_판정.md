# GLIM4-01 CSS8 판정

날짜: 2026-09-03
판정: `SEALED_FAIL_CSS8_BACKOFF`

가설: 글자마다 실행비트를 8비트 XOR로 접고, 최근 8글자 접힌 값을
64비트 키로 잡아 4-01 long miss 때만 다음 비트를 읽는다.
비트 order-128 확대가 아니다.

400k smoke (`GLIM4_01_CSS8_SMOKE_400K.json`):
TRUE local 5.995 → mix 6.065 (이득 −0.070). backoff 비율 0.5%.
local long이 이미 대부분을 먹고, 빈칸에 넣은 글자접미사는 더 나빴다.

표 크기·stride 길이 수리판은 열지 않는다.
