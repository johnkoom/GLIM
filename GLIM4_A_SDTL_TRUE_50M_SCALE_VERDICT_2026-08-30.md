# GLIM4-A SDTL TRUE 50M scale 판정

날짜: 2026-08-30  
판정: `PASS_SDTL_TRUE_50M_CAPACITY_EXACTNESS_NATIVE_READ`

- source live rows: `28,502,323`; deployed `350,435,025 B`; drop rate `0.0000822522`
- SDTL padded nodes: `37,874,910`
- Matrix deployed: `141,951,908 B` (`0.405073x`)
- Matrix address: `19,530,456 B` (`0.085653x` raw key)
- 저장·reload live 전수 exact; overflow 61개 full count 전수 exact
- observed peak RSS: `3,068,588,032 B`; elapsed `331.63s`
- prefix18 포함 total: `144,049,816 B` (`0.411060x`)
- prefix18 포함 address: `21,627,864 B` (`0.094851x` raw key)
- native p95: `1.94667us`; binary search 대비 `4.84299x`

모든 사전 gate가 통과했다. 동일 mechanism은 1M→10M→50M에서 규모가 커질수록 기존 장부 대비
용량비와 상대 조회비가 개선됐다. 100M은 기존 봉인 checkpoint의 무재학습 변환만 연다.

이는 generic exact ledger backend의 공학 성공이다. 예측 BPC·의미·canonical ownership 성공은 아니다.

근거:

- `GLIM4_A_SDTL_TRUE_50M_SCALE_PREREG_2026-08-30.md`
- `GLIM4_A_ELCC_TRUE_50M_20260830/TRUE/build.json`
- `GLIM4_A_SDTL_MATRIX_SBWT_TRUE_50M_RESULT_20260830.json`
- `GLIM4_A_SDTL_PREFIX18_READ_TRUE_50M_RESULT_20260830.json`
