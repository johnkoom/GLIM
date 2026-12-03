# GLIM4-01 PGSF 판정

날짜: 2026-09-03
판정: `SEALED_FAIL_PGSF_COUNT_MIX`

가설: 8글자 뒤 rolling-64 스냅샷을 현재 초·중·종 필드 phase와 섞어
다음 비트를 읽고, 4-01 local과 카운트 혼합한다.

400k smoke (`GLIM4_01_PGSF_SMOKE_400K.json`):
TRUE local 5.995 → mix 12.492 (이득 −6.50).
far-only 문자 BPC 18.87, hit 0.996. 스킵 프레임 해시가 다음 비트를
거의 동전 수준으로 읽고, 질량이 큰 far가 local을 덮어썼다.

lag·혼합비 수리판은 열지 않는다. 4-01 64비트 키 확대도 아니다.
다음 후보는 비트 stride가 아니라 **글자 stride 접미사**여야 한다.
