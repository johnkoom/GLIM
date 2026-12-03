# GLIM4-A SDTL TRUE 100M scale 판정

날짜: 2026-08-30  
판정: `PASS_SDTL_TRUE_100M_CAPACITY_EXACTNESS_NATIVE_READ`

- 봉인 NPZ SHA exact 외장화: live `41,313,682`, overflow `382`
- source deployed: `504,175,185 B`
- SDTL padded nodes: `57,131,958`
- Matrix deployed: `203,130,601 B` (`0.402897x`)
- Matrix address: `29,459,850 B` (`0.089135x` raw key)
- 저장·reload live key 전수 exact, count 배열·overflow 382개 전수 exact
- observed peak RSS: `4,614,582,272 B`; elapsed `476.27s`
- prefix18 포함 total: `205,228,510 B` (`0.407058x`)
- prefix18 포함 address: `31,557,258 B` (`0.095481x` raw key)
- native p95: `2.18262us`; binary search 대비 `5.10754x`

모든 100M 사전 gate가 통과했다. SDTL storage/read 기전은 1M→10M→50M→100M actual build에서
연속 생존했다. 이 분기의 용량·exactness·CPU read 검증은 완료다.

예측함수는 기존 LCC와 같고 canonical ownership은 실패했으므로 새 의미학습 또는 Transformer
승리로 해석하지 않는다.

근거:

- `GLIM4_A_SDTL_TRUE_100M_SCALE_PREREG_2026-08-30.md`
- `GLIM4_A_ELCC_TRUE_100M_EXTERNAL_RESULT_20260830.json`
- `GLIM4_A_SDTL_MATRIX_SBWT_TRUE_100M_RESULT_20260830.json`
- `GLIM4_A_SDTL_PREFIX18_READ_TRUE_100M_RESULT_20260830.json`
