# GLIM4-A SDTL TRUE 100M scale 사전등록

날짜: 2026-08-30  
상태: 실행 전 고정

## 가설

동일 SDTL+prefix18이 1M·10M·50M에서 exactness·capacity·native read를 연속 통과했다. 기존에
봉인된 100M LCC checkpoint를 재학습 없이 같은 format으로 변환하면 이 추세가 유지돼야 한다.

## 고정 입력과 실행

- input: `GLIM4_LCC_TRUE_100M_PACKED_20260826.npz`
- bytes: `504,176,539`; SHA-256:
  `dcd164bb0776096b951f6256eec9f2fdbf7c8a875c56a8bdfaab9071a020caec`
- NPZ member를 byte-exact `.npy`로 외장화한 뒤 Matrix-SBWT를 적용한다.
- 재학습, order/code/count 변경, SHUFFLE/TOKEN 품질 재실험은 0이다.
- prefix bits `18`, read query seed `418809`, CPU only.

## 생존 gate

- 외장화 member file SHA/shape/dtype 일치, sorted unique, overflow 위치·full count 일치
- Matrix reload 뒤 live key 전수 exact, count와 overflow 전수 exact, absent false positive 0
- Matrix bytes `<=0.70x` source, address `<=0.50x` raw key
- prefix18 포함 total `<=0.75x` source, address `<=0.50x` raw key
- prefix18 p95 `<=10us`, native binary search의 `<=10x`, membership/count exact
- Matrix observed peak RSS `<=7 GiB`, elapsed `<=30분`

실패하면 100M actual backend는 탈락이다. 통과하면 SDTL-A의 storage/read scale은 완료하지만,
prediction/BPC·canonical GLIM ownership·Transformer 승리를 주장하지 않는다.
