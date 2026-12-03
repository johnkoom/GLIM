# GLIM4-A Direct Split-Rail Writer TRUE 1M 판정

날짜: 2026-08-30  
판정: `KILL_DSRW_TRUE_1M__MEMORY_GATE_FAIL`

zero/one rail 방식은 DSW의 keys/count/overflow/short/global/stats/codes/lengths 모든 배열과 exact
일치했고 event conservation, drop 0, collision recovery도 통과했다. 실행시간은 `4.3765s`였다.

그러나 observed peak RSS가 `824,397,824 B`로 사전 `0.60 GiB` 한도 `644,245,094 B`를 넘었다.
따라서 10M 실행을 금지하고 현재 split-rail 구현을 봉인한다. threshold 완화나 rail/sort 재튜닝은
하지 않는다. DSW 1M과 SDTL storage/read 1M→100M 성공은 영향받지 않는다.

근거:

- `GLIM4_A_DSRW_1M_10M_PREREG_2026-08-30.md`
- `GLIM4_A_DSRW_TRUE.py`
- `GLIM4_A_DSRW_TRUE_1M_RESULT_20260830.json`
