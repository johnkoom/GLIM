# GLIM4-P 연속탐색 Cycle 202 — SDTL→RPPER 100M 통합 PASS

날짜: 2026-08-30  
판정: `PASS_EXACT_SDTL_RPPER_100M__78P16MB__P95_6P53US`

RPPER를 SDTL colex value order로 교정해 주소와 값을 실제 연결했다. total `78,156,364 B`로 원
504,175,185 B의 15.5018%이며, 65,536 mixed live/absent query에서 membership과 exact KT posterior를
모두 복원했다. end-to-end p95는 `6.533us/query`다.

이로써 A의 frozen `address + posterior value + selective read` 공학은 완료 수준이다. scalable direct
Write는 BSEW failure로 미완이며, prediction/BPC/semantic relation law는 여전히 열린 문제다.
