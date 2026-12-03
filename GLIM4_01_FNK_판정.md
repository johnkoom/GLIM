# GLIM4-01 far-nibble key 판정

날짜: 2026-09-03
판정: `SEALED_FAIL_FNK_LAG8`

가설: 4-01 키 폭은 64비트로 두고, rolling의 상위 8비트를
글자 t-8 실행 xor8과 XOR해 한 표에서 다음 비트를 읽는다. p 혼합 없음.

400k smoke (`GLIM4_01_FNK_SMOKE_400K.json`):
TRUE vanilla 5.995 → splice 6.336 (이득 −0.340).
long hit 0.515 → 0.122. 같은 표 칸을 256갈래로 쪼개서 적중만 줄었다.

표 비트 늘려 메우는 수리판은 4-01 장부 확대라 열지 않는다.
