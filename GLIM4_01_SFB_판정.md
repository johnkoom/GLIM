# GLIM4-01 short-far backoff 판정

날짜: 2026-09-03
판정: `SEALED_FAIL_SFB_12_8_LAG8`

가설: long 64비트 적중은 그대로 두고, short 20비트 중 8비트를
글자 t-8 실행 xor8로 바꾼다. 용량 동일, p 혼합 없음, 장부 키 확대 없음.

400k smoke (`GLIM4_01_SFB_SMOKE_400K.json`):
TRUE vanilla 5.995 → sfb 7.460 (이득 −1.465).
short hit 0.483 → 0.477. 적중률은 비슷하고 조건부만 나빠졌다.
8비트의 최근 rolling이 t-8 xor8보다 다음 비트에 훨씬 쓸모 있다.

lag·분할비 수리판은 열지 않는다. t-8 단일 xor8을 다음 비트 주소로
쓰는 계열은 이 용량 교환까지 포함해 닫는다.
