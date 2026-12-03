# GLIM4-A SDTL TRUE 10M scale 사전등록

날짜: 2026-08-30  
상태: 실행 전 고정

## 성공원인 기반 가설

TRUE 1M에서 64-bit GLIM history의 63-bit overlap을 Matrix-SBWT 주소로 공유하고 count를 colex
순서로 붙인 장부가 exactness·capacity·CPU read gate를 통과했다. 같은 고정 mechanism은 live
row가 늘어도 key별 64-bit 독립 저장보다 낮은 bytes를 유지하고 prefix18 read도 유지돼야 한다.

## 고정 실행

1. 기존 ELCC 고정 config로 TRUE 10M source만 작성한다: train chars 10,000,000, table bits 25,
   seed 714101, cache SHA `ddcddc20...faf015`.
2. order/smoothing/code/packing은 변경하지 않는다. 1M에서 실패한 SHUFFLE/TOKEN 품질 경쟁은
   재실험하지 않고 generic storage scale만 본다.
3. 동일 Matrix-SBWT build와 prefix18 sidecar/read를 사용한다.
4. CPU only. 결과 뒤 prefix 길이·threshold 튜닝 금지.

## 생존 gate

- source hash drop rate `<0.01`, sorted unique, packing exact checks 전부 참
- Matrix-SBWT 저장·reload 뒤 모든 live key exact, count 배열 exact, absent sample false positive 0
- Matrix 장부 bytes `<=0.70x` source ELCC deployed bytes
- Matrix address bytes `<=0.50x` raw key bytes
- prefix18 포함 총 bytes `<=0.75x` source, 총 address `<=0.50x` raw key
- 새 seed `418807`의 prefix18 membership/count exact, p95 `<=10us`, native binary search의 `<=10x`
- 기존 source/SDTL 파일 overwrite 0

실패하면 50M/100M으로 확장하지 않는다. 통과해도 이는 generic exact ledger scale 성공이며
GLIM-P 예측/의미/Transformer 승리 주장이 아니다.
