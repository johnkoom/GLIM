# GLIM4-P 연속탐색 Cycle 197 — SDTL tiered value codec 100M

날짜: 2026-08-30  
판정: `EXACT_LEDGER_100M_20P9_PERCENT_PASS__PREDICTIVE_LAW_STILL_OPEN`

100M colex count를 4/8/16/32-bit tier와 2-bit tag, 512-row class-rank block으로 저장했다.
4,131만 count 전수 exact를 유지하며 value `165.26MB -> 65.36MB`, 전체 시스템
`504.18MB -> 105.33MB`를 달성했다. full read p95 `2.541us`, binary-search 대비 `6.557x`다.

이는 actual file/reload 결과이며 SDTL의 address/value/read 공학은 완료 수준이다. GLIM-P residual
prediction law는 나오지 않았으므로 별도 열린 문제로 유지한다.
