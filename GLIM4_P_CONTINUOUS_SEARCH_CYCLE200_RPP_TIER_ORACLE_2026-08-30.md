# GLIM4-P 연속탐색 Cycle 200 — RPP posterior palette oracle

날짜: 2026-08-30  
판정: `KILL_RPP_TIER_CODEC__POSTERIOR_PALETTE_SIGNAL_CONFIRMED`

SDTL이 address 하한을 깨면서 다시 열린 exact KT-posterior palette를 100M에서 감사했다. 4,131만 row는
25.1만 rational로 합쳐졌고 상위 16개가 60.4%, entropy는 6.8464 bit/row였다. 그러나 고정 2-bit tag
tier codec은 value 47.21MB, combined 87.18MB로 잠근 80MB/20% gate를 실패했다.

tier codec은 봉인한다. 다만 실패 원인이 10.33MB fixed tag이고 entropy lower bound는 35.36MB라,
tag 없는 block entropy stream은 별도 비동형 후보로만 이론감사를 허용한다.
