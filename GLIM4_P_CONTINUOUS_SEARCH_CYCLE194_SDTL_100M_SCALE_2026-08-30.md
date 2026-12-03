# GLIM4-P 연속탐색 Cycle 194 — SDTL TRUE 100M scale

날짜: 2026-08-30  
판정: `GENERIC_LEDGER_SCALE_PASS_100M__STORAGE_READ_BRANCH_COMPLETE`

봉인 100M checkpoint를 재학습 없이 외장화하고 live `41,313,682` rows와 overflow 382개를
전수 exact 복원했다. prefix18 포함 총장부는 기존의 40.71%, address는 raw key의 9.55%,
native p95 `2.183us`, binary-search 대비 `5.108x`다. peak RSS 4.61GB, 7.94분이다.

SDTL의 exact storage/read scale은 완료다. GLIM-P는 residual 예측법을 계속 요구한다. 별도로
학습기의 dense hash를 SDTL-native sort/aggregate로 치환하는 공학 축만 열 수 있다.
