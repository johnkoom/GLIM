# GLIM4-A SDTL TVC TRUE 100M 판정

날짜: 2026-08-30  
판정: `PASS_SDTL_TVC_TRUE_100M`

- live count rows: `41,313,682`
- class 4/8/16/32-bit: `31,115,967 / 9,087,545 / 1,109,788 / 382`
- 기존 fixed value files: `165,259,952 B`
- TVC value+manifest: `65,357,247 B` (`0.395481x`)
- SDTL address + TVC + prefix18 총배포: `105,325,805 B`
- 원 ELCC 100M 대비: `0.208907x` — 79.11% 감소
- 저장·reload count 41,313,682쌍 전수 exact
- overflow 382개와 live/absent query exact
- full address+count p95: `2.54133us`
- native binary search 대비: `6.55714x`
- observed peak RSS: `1,001,033,728 B`; elapsed `13.35s`

모든 사전 gate가 통과했다. 100M exact 장부를 약 105.33MB로 실행 가능하게 만든 실제 codec이다.
주소, count, read가 모두 압축된 GLIM4-A/SDTL backend의 현재 최종형으로 보존한다.

예측함수와 BPC는 기존 LCC와 같고 matched canonical ownership은 실패했으므로 GLIM-P 의미알고리즘
또는 Transformer 승리로 해석하지 않는다.

근거:

- `GLIM4_A_SDTL_TVC_TRUE_100M_PREREG_2026-08-30.md`
- `GLIM4_A_SDTL_TVC_RANK_SELFTEST.py`
- `GLIM4_A_SDTL_TVC_TRUE_100M.py`
- `GLIM4_A_SDTL_TVC_TRUE_100M_RESULT_20260830.json`
- `GLIM4_A_SDTL_TVC_TRUE_100M_20260830/manifest.json`
