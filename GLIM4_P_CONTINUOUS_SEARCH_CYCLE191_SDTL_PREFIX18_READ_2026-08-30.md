# GLIM4-P 연속탐색 Cycle 191 — SDTL prefix18 read

날짜: 2026-08-30  
판정: `GENERIC_LEDGER_CAPACITY_AND_NATIVE_READ_PASS_1M`

Cycle190의 실패원인인 64회 rank 중 첫 18회를 `2^18` interval 조립표로 고정했다. 예상
`9.421x`보다 좋은 native binary-search 대비 `7.906x`, p95 `1.498us`를 얻었다. 총 배포량은
기존 exact 장부의 59.97%, address는 raw key의 21.43%이며 exactness가 유지됐다.

SDTL은 TRUE 1M의 generic exact backend로 생존한다. 다음은 같은 기전의 10M build-memory/bytes
gate다. GLIM-P 승격에는 별도로 residual prediction 이득과 matched-control ownership이 필요하다.
