# GLIM4-A SDTL Matrix-SBWT TRUE 1M 판정

날짜: 2026-08-30  
판정: `PASS_SDTL_MATRIX_SBWT_TRUE_1M_REFERENCE_BUILD`

## 결과

- 64-bit live 주소: `2,273,994`
- source / padded node: `43,912 / 3,489,061`
- 저장 후 live 주소 전수 재조회: exact
- 저장 후 count 배열 전수 대조: exact
- absent 100,000 pre-save / 10,000 reload: false positive 0
- 기존 exact 장부: `35,694,345 B`
- SDTL 실제 배포 파일: `19,307,617 B` (`0.540915x`)
- 기존 raw key: `18,191,952 B`
- SDTL address index: `1,800,246 B` (`0.098958x`)
- 관측 peak RSS: `314,286,080 B`
- Python scalar p95: `155.4 us`; numpy key binary search p95: `5.0 us` (`31.08x` 느림)

## 객관적 판정

주소 겹침을 실제 장부 구조에 반영하면 key 저장비를 약 90.1% 제거할 수 있다는 가설은
자연 TRUE 1M에서 실측 통과했다. 이는 projection이 아니라 mmap 재로딩 후 전수 exact 검증된
공학 양성이다.

현재 구현은 Python reference라 조회 속도 gate는 실패다. prediction function과 BPC는 변하지
않았고, matched control의 canonical ownership도 Cycle188에서 실패했다. 따라서 GLIM 고유
예측 알고리즘 성공이 아니라 `generic exact ledger backend` 성공으로만 보존한다.

## 다음 gate

동일 format과 exactness를 유지한 native rank/read 또는 충분히 큰 10M reference에서 bytes·build
memory를 확인한다. 속도나 확장성이 닫히면 50M/100M은 실행하지 않는다.

## 근거

- `GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_PREREG_2026-08-30.md`
- `GLIM4_A_SDTL_MATRIX_SBWT_64BIT_STRUCTURAL_CROSSCHECK.py`
- `GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_BUILD.py`
- `GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_RESULT_20260830.json`
- `GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_20260830/manifest.json`

SHA-256:

- prereg: `5eb9ad08a2dd197df3613ac3dc71dd4d2e2a74a7d71a91216856d767560923d0`
- build code: `bfb5feb22e885872b120cbe65af46a49c734a119de86f3753ca8afd370d2c703`
- result: `8978218076572b7efdb1db4e99b53facc59a663c7ef7b246d937b92454cf4147`
- structural crosscheck: `e1735e0d652d2d57cf150c8d0b60351c58699da2c9b1afa5f45b0d8bff43c5b0`
