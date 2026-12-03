# GLIM4-A SDTL TRUE 50M scale 사전등록

날짜: 2026-08-30  
상태: 실행 전 고정

## 가설

동일 SDTL+prefix18이 1M과 10M에서 exactness·capacity·native read를 통과했고 10M 비율이 더
좋았다. mechanism 변경 없이 TRUE 50M에서도 기존 uint64 key 장부보다 작고 정확한 실행장부를
만들 수 있어야 한다.

## 고정 실행

- ELCC TRUE source: train chars `50,000,000`, table bits `27`, seed `714101`
- cache SHA: `ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015`
- Matrix-SBWT mechanism 불변, prefix bits `18` 불변
- read query seed `418808`, live/absent 각 32,768, 9회
- CPU only, SHUFFLE/TOKEN 품질경쟁과 BPC 재평가 금지

## 생존 gate

- source drop rate `<0.01`, packing exact checks 전부 참
- 저장·reload live key 전수 exact, count exact, absent false positive 0
- Matrix bytes `<=0.70x` source, address `<=0.50x` raw key
- prefix18 포함 총 bytes `<=0.75x` source, address `<=0.50x` raw key
- prefix18 p95 `<=10us`, native binary search의 `<=10x`, membership/count exact
- Matrix observed peak RSS `<=6 GiB`, elapsed `<=20분`

실패하면 100M actual build를 금지한다. 통과하면 100M은 기존 봉인 checkpoint를 직접 변환하는
마지막 공학 scale만 열 수 있다. 어떤 결과도 GLIM 고유 예측/의미 성공으로 확대하지 않는다.
