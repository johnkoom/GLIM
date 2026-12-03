# GLIM4-A SDTL TRUE 10M scale 판정

날짜: 2026-08-30  
판정: `PASS_SDTL_TRUE_10M_CAPACITY_EXACTNESS_NATIVE_READ`

## source

- train chars: `10,000,000`
- live rows: `11,395,788`
- hash drop rate: `0.00405482` (`<0.01`)
- packing exact checks: 전부 참
- ELCC deployed: `145,155,873 B`

## SDTL + prefix18

- padded nodes: `18,583,407`
- 저장·reload live key 전수 exact, count 배열 exact
- Matrix deployed: `63,577,831 B` (`0.437997x`)
- Matrix address: `9,583,260 B` (`0.105118x` raw key)
- observed peak RSS: `1,446,170,624 B`
- prefix18 포함 total: `65,675,739 B` (`0.452450x`)
- prefix18 포함 address: `11,680,668 B` (`0.128125x` raw key)
- native p95: `1.61666 us/query`
- native binary search 대비: `5.23916x`

모든 사전 gate가 통과했다. 1M의 exact capacity/read 성공이 10M에서도 개선된 비율로 재현됐다.
따라서 동일 기전의 50M scale을 연다. 예측함수와 BPC는 불변이고 canonical ownership은 아니므로
GLIM-P 성공이나 Transformer 승리 주장은 금지한다.

근거:

- `GLIM4_A_SDTL_TRUE_10M_SCALE_PREREG_2026-08-30.md`
- `GLIM4_A_ELCC_TRUE_10M_20260830/TRUE/build.json`
- `GLIM4_A_SDTL_MATRIX_SBWT_TRUE_10M_RESULT_20260830.json`
- `GLIM4_A_SDTL_MATRIX_SBWT_TRUE_10M_RESULT_LABEL_NOTE_2026-08-30.md`
- `GLIM4_A_SDTL_PREFIX18_READ_TRUE_10M_RESULT_20260830.json`
