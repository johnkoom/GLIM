# GLIM4-P 연속탐색 Cycle 189 — SDTL natural 1M exact build

날짜: 2026-08-30  
판정: `GENERIC_EXACT_LEDGER_BUILD_PASS__NATIVE_SPEED_AND_GLIM_OWNERSHIP_OPEN`

Cycle188의 보수 projection을 실제 Matrix-SBWT 장부로 구현했다. 독립 tuple reference와 64-bit
optimized builder의 colex/X0/X1/cardinality를 256 random set에서 교차검증한 뒤 자연 TRUE 1M의
`2,273,994` live 주소를 빌드했다.

저장·mmap 재로딩 뒤 모든 live key와 count 배열을 exact 복원했다. 장부는
`35.69MB -> 19.31MB`, address index는 `18.19MB -> 1.80MB`가 됐다. 따라서 bit transition의
63-bit overlap을 주소와 학습 count가 공유하는 공학 구조는 실제로 성립한다.

그러나 Python scalar p95는 `155.4us`로 numpy binary search `5.0us`보다 `31.08x` 느리다.
또한 prediction/BPC는 불변이며 canonical ownership은 Cycle188에서 이미 실패했다. SDTL은
GLIM-A의 exact backend로 보존하되 GLIM-P 성공으로 승격하지 않는다.

다음은 format을 바꾸지 않는 native rank/read 속도 smoke 또는 10M build-memory gate다. 동시에
GLIM-P는 동일 canonical bit law가 prediction residual까지 줄이는 별도 가설만 계속 연다.

근거: `GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_VERDICT_2026-08-30.md`
