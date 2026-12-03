# GLIM4-P 연속탐색 Cycle 193 — SDTL TRUE 50M scale

날짜: 2026-08-30  
판정: `GENERIC_LEDGER_SCALE_PASS_50M__OPEN_100M_CONVERSION`

TRUE 50M live `28,502,323` rows와 overflow 61개를 포함해 reload 전수 exact를 통과했다.
prefix18 포함 장부는 기존의 41.11%, address는 raw key의 9.49%, native p95 `1.947us`, binary
search 대비 `4.843x`다. peak RSS 3.07GB, 5.53분으로 resource gate도 통과했다.

100M은 기존 봉인 packed checkpoint를 재학습 없이 변환하는 마지막 scale만 연다.
