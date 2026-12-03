# GLIM4-P 연속탐색 Cycle 190 — SDTL native read

날짜: 2026-08-30  
판정: `NATIVE_ABSOLUTE_SPEED_PASS__RELATIVE_GATE_FAIL`

동일 packed SDTL을 Numba/LLVM CPU batch로 읽었다. exactness는 전부 통과하고 Python scalar
`155.4us`가 native `2.3715us`로 65.53배 빨라졌다. 그러나 native binary search 대비
`13.1072x`라 고정한 `10x` 상대 gate는 실패했다.

따라서 현재 read path를 봉인한다. 관측된 실패원인인 64회 rank를 줄이는 고정 prefix 조립표는
별도 기전으로 한 번 열 수 있지만 threshold 완화나 같은 구현 재튜닝은 금지한다.
