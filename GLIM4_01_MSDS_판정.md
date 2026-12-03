# GLIM4-01 mass-select dual suffix 판정

날짜: 2026-09-03
판정: `SEALED_FAIL_MSDS_STRIDE8`

가설: 4-01 last-64 표는 그대로 두고, 글자 xor8 8개짜리 접미사 표를
추가로 둔다. 둘 다 적중하면 카운트가 큰 쪽의 p만 쓴다. 평균 없음.

400k smoke (`GLIM4_01_MSDS_SMOKE_400K.json`):
TRUE local 5.995 → sel 6.298 (이득 −0.303). stride 선택 비율 2.1%.
적중 많은 글자접미사가 희귀 64비트 키를 덮을 때 독이다.

## 이 계열 묶음 봉인

400k에서 다음비트 해시표로 먼 칸을 넣는 법은 전부 4-01보다 나빴다.

PGSF 혼합, CSS8 miss backoff, DLL 재조회, LTFS 글자 log가산,
FNK 키 쪼개기, SFB short 비트 교환, MSDS 질량 선택.

다음 후보는 **두 번째 다음비트 표를 4-01 옆에 두는 것**이 아니어야 한다.
