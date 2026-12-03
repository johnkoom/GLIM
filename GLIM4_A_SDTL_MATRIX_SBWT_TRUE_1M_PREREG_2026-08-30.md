# GLIM4-A/SDTL Matrix-SBWT TRUE 1M reference build 사전등록

날짜: 2026-08-30  
상태: `PREREGISTERED__AUTONOMOUS_REFERENCE_BUILD`

## 입력과 범위

- 입력: `GLIM4_A_ELCC_1M_20260830/TRUE`의 봉인된 2,273,994 live order64 rows.
- validation score와 원문 corpus는 읽지 않는다.
- GPU, 새 학습, 외부 model/weight/embedding/teacher는 없다.
- 예측함수와 count는 바꾸지 않고 64-bit key membership 표현만 바꾼다.

## 실제 reference codec

source key마다 `$`-prefix dummy path를 deduplicate하고 padded node set을 colex order로 정렬한다.
Matrix-SBWT `X0/X1`, live marker를 uint64 bitvector로 저장한다. 각 bitvector는 512-bit
superblock uint64 rank와 word 내부 uint16 rank를 둔다. count는 colex live order의 uint16
zero/one으로 exact 재배열한다.

이번에는 TCL value codec을 합치지 않는다. 주소 index의 실제 정확성과 용량을 분리 측정하기
위해 fixed count를 유지한다.

## Gate

1. build 전과 strict mmap reload 뒤 2,273,994 live key 전부의 colex rank/count exact.
2. deterministic absent key 100,000개의 false positive 0.
3. `sum(X0)+sum(X1)=padded_nodes-1`.
4. 실제 배포 파일 전체가 기존 TRUE 1M 35,694,345 B의 `<=0.70x`.
5. `X0/X1/live + rank directory`가 기존 raw key 18,191,952 B의 `<=0.50x`.
6. 모든 output file SHA와 dtype/shape를 manifest에 기록한다.

scalar Python rank/select latency는 진단만 한다. reference Python의 느린 p95를 알고리즘
사망문으로 쓰지 않지만, native implementation 없이 production speed를 주장하지 않는다.

## 산출물

- `GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_BUILD.py`
- `GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_20260830/`
- `GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_RESULT_20260830.json`

