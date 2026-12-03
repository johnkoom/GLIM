# GLIM4-P 연속탐색 Cycle 185 — Boundary-Aligned Law와 장부 결합 중복감사

날짜: 2026-08-30  
판정: `BLOCKED_REPEAT__BOUNDARY_LAW_PLUS_EXACT_LEDGER_ALREADY_FAILED`

Boundary-Aligned Bit Law는 1M에서 문자경계 `(char_back,bit_from_end)`를 따라 먼 비트의 인과
신호를 보였지만 standalone character BPC는 6.7731이었다. 이를 order64와 섞은 기존 봉인
진단은 base 4.8440에서 fusion 4.8758로 `-0.03176 BPC` 악화했다.

100M GRB도 같은 성공법칙 계열을 LCC count=2 대체에 사용했으나 PRUNE 3.4922에서 GRB
3.4992로 `-0.00705 BPC` 악화했고 canonical ownership도 음수였다. LPCO는 LCC posterior를
직접 목표로 바꿔도 static last64 circuit가 teacher gain을 회수하지 못했다.

따라서 boundary learner를 exact ledger의 fallback, residual, mixer, replacement로 다시 붙이는
가설은 SLL/GRB/LPCO와 동형이다. depth, lag, weight, support bin을 바꿔 재실험하지 않는다.

근본·형식·공학 결론:

- GLIM 문자경계 정렬은 실제 국소 인과신호다.
- 국소 형식신호가 exact episodic posterior를 대체한다는 주장은 반증됐다.
- 이 성공은 새 장부 혼합이 아니라 장부 주소/값의 exact 중복 제거에만 참고할 수 있다.

