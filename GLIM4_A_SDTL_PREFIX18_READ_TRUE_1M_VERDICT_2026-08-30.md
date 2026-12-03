# GLIM4-A SDTL prefix18 read TRUE 1M 판정

날짜: 2026-08-30  
판정: `PASS_SDTL_PREFIX18_READ_TRUE_1M`

첫 18-bit interval을 고정 조립표로 저장해 online rank를 `64 -> 46`회로 줄였다. 새 seed의
65,536 query membership과 32,768 live count는 모두 exact였다.

- p95: `1.49796 us/query`
- native binary search 대비: `7.90589x` (`<=10x` 통과)
- base+sidecar: `21,405,524 B`, 기존 장부의 `0.599690x`
- address index+sidecar: `3,897,654 B`, raw key의 `0.214252x`

따라서 TRUE 1M에서 exactness·capacity·CPU read 세 gate가 동시에 통과했다. 이는 generic
binary overlap ledger backend의 생존 판정이다. prediction/BPC와 canonical GLIM ownership은
여전히 미확인/실패 상태라 GLIM-P 성공으로 승격하지 않는다.

근거:

- `GLIM4_A_SDTL_PREFIX18_READ_TRUE_1M_PREREG_2026-08-30.md`
- `GLIM4_A_SDTL_PREFIX18_READ_TRUE_1M.py`
- `GLIM4_A_SDTL_PREFIX18_READ_TRUE_1M_RESULT_20260830.json`
- `GLIM4_A_SDTL_PREFIX18_TRUE_1M_20260830/manifest.json`
