# GLIM4-A SDTL Tiered Value Codec TRUE 100M 사전등록

날짜: 2026-08-30  
상태: 실행 전 고정

## 성공원인 기반 가설

100M SDTL address는 `29.46MB`지만 colex count가 uint16 두 개라 약 `165.25MB`다. train-only
분포 감사에서 `75.314%`가 zero/one 모두 4-bit, `97.313%`가 모두 8-bit 안이었다. 따라서 count
폭을 row마다 고정하지 않고 관측 폭 class로 분리하면 exact random read를 유지하며 크게 줄어든다.

## 고정 codec

- class 0: zero/one `<=15`, payload 한 byte nibble pair
- class 1: `<=255`, payload uint8 두 개
- class 2: `<=65535`, payload uint16 두 개
- class 3: 그 이상, payload uint32 두 개
- class tag: 두 packed bitplane
- random rank: 512-row block마다 4-class cumulative uint32, block 내부 최대 8 word popcount
- base SDTL/prefix18/count 값은 변경하지 않는다. CPU only.

## 생존 gate

1. reload 후 100M live `41,313,682` count pair 전수 exact
2. overflow 382개와 새 seed `418811` live/absent query exact
3. TVC value files `<=0.45x` 기존 fixed value files
4. SDTL address+TVC+prefix18 총배포 `<=0.25x` 원 ELCC 100M
5. full address+count read p95 `<=3us/query`, native binary search의 `<=7x`
6. base SDTL/prefix manifest SHA 불변, peak RSS `<=2 GiB`, elapsed `<=10분`

실패하면 tier/block/threshold를 재탐색하지 않고 TVC를 봉인한다. 이는 exact ledger value codec이며
prediction/BPC·canonical ownership 주장이 아니다.
