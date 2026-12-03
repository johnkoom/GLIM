# GLIM4-A SDTL native read TRUE 1M 판정

날짜: 2026-08-30  
판정: `KILL_CURRENT_NATIVE_READ_PATH`

65,536 query의 membership과 32,768 live count는 모두 exact였다. Numba/LLVM batch p95는
`2.3715 us/query`로 절대 `10 us` gate는 통과했지만, 동일 native binary search
`0.1809 us/query` 대비 `13.1072x`라 사전등록한 `10x` gate를 실패했다.

Python interpreter가 주병목이라는 가설은 맞았지만 64회 rank의 고정 비용이 남았다. 현재
bit-at-a-time read path는 봉인한다. 장부의 bytes 성공은 유지되며 prediction/BPC 성공은 아니다.

근거:

- `GLIM4_A_SDTL_NATIVE_READ_TRUE_1M_PREREG_2026-08-30.md`
- `GLIM4_A_SDTL_NATIVE_READ_TRUE_1M.py`
- `GLIM4_A_SDTL_NATIVE_READ_TRUE_1M_RESULT_20260830.json`
