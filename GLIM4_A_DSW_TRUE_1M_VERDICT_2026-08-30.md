# GLIM4-A Direct Sorted Writer TRUE 1M 판정

날짜: 2026-08-30  
판정: `PASS_DSW_TRUE_1M_AND_SDTL_INTEGRATION`

모든 `20,535,201` long 사건을 정렬·집계해 drop 0으로 보존했다. 기존 hash의 live count,
dead singleton, reported drop을 합친 값과 exact 일치했고, 버려졌던 2,553 사건을 회수해 live
row가 `2,273,994 -> 2,274,345`로 351개 늘었다. order20/global count도 exact 일치했다.

- DSW elapsed: `7.21s`
- observed peak RSS: `841,441,280 B`
- DSW source deployed: `35,698,557 B`
- SDTL+prefix18: `21,400,160 B` (`0.599468x`)
- native p95: `1.48307us`; binary-search 대비 `7.66090x`
- source→SDTL 저장·reload 전수 exact

따라서 dense hash drop을 없앤 direct Write와 SDTL Read의 연결은 성립한다. 다음은 target bit를
0/1 rail로 분리해 argsort index를 제거하는 메모리 개선이다. BPC/의미 성공 주장은 아니다.

근거:

- `GLIM4_A_DSW_TRUE_1M_PREREG_2026-08-30.md`
- `GLIM4_A_DSW_TRUE_1M_RESULT_20260830.json`
- `GLIM4_A_DSW_SDTL_TRUE_1M_RESULT_20260830.json`
- `GLIM4_A_DSW_SDTL_PREFIX18_TRUE_1M_RESULT_20260830.json`
