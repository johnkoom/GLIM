# GLIM4-P 연속탐색 Cycle 192 — SDTL TRUE 10M scale

날짜: 2026-08-30  
판정: `GENERIC_LEDGER_SCALE_PASS_10M__OPEN_50M`

TRUE 10M live `11,395,788` rows를 동일 SDTL로 변환해 reload 전수 exact를 확인했다. prefix18 포함
총 bytes는 기존 ELCC의 45.24%, address는 raw key의 12.81%다. native p95는 `1.617us`, binary
search 대비 `5.239x`로 1M보다 상대 성능도 좋아졌다. 관측 peak RSS는 1.45GB였다.

generic ledger backend는 10M scale을 통과해 50M을 연다. GLIM-P residual/ownership은 별개다.
