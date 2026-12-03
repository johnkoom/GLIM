# GLIM4-A Bit-Sharded External Writer 1M→10M 사전등록

날짜: 2026-08-30  
상태: 실행 전 고정

## 성공원인 기반 가설

DSW는 exact Write를 증명했지만 전체 `(key,target)` 정렬이 RAM을 썼고, DSRW도 두 rail 전체를
동시에 RAM에 두어 1M peak gate를 실패했다. rolling context와 target이 모두 bit이므로
`target 1bit + key high 8bit`의 고정 512 shard로 사건을 mmap에 직접 partition하고, 한 shard씩만
정렬·run aggregate하면 exactness를 유지하면서 working set을 줄일 수 있다.

이것은 예측법칙 실험이 아니라 학습 Write와 SDTL 장부 사이의 scalable exact compiler 실험이다.

## 고정 메커니즘

```text
pass 1: 512 shard event 수 exact count
pass 2: prefix-sum된 mmap 구간에 uint64 rolling key 직접 emit
reduce: key high8 순서로 zero/one shard만 in-place sort, run count, merge
output: globally sorted live key와 exact zero/one count를 순차 기록
```

- shard bit 수는 8로 고정한다.
- target rail 2개와 합쳐 512 shard다.
- live threshold는 기존 DSW와 동일한 total count `>=2`다.
- key width, context64, order20, seed, frozen vocab/cache는 기존 DSW와 동일하다.
- 결과 뒤 shard 수·sort·threshold를 조정하지 않는다.

## 실행·gate

### 1M

- DSW의 keys/count/overflow/short/global/codes/lengths/stats 전 배열 exact
- long-event conservation, drop 0, globally sorted unique, live count `>=2`
- peak RSS `< 824,397,824 B`(실패한 DSRW 실측보다 작음)
- elapsed `<=5분`, temporary event file `= 8 * long_events`

### 10M

1M 모든 gate 통과 때만 실행한다.

- long-event conservation, drop 0
- 기존 hash collision accounting exact
- 기존 hash live key 전부 존재, zero/one component nondecrease
- order20/global exact, overflow exact, globally sorted unique
- peak RSS `<=2 GiB`, elapsed `<=20분`
- temporary event file `= 8 * long_events`

10M 통과 시 결과는 SDTL 입력계약과 동일한 sorted key/count artifact다. BPC·의미·Transformer 승리
주장은 하지 않는다. 실패 시 shard 수를 바꿔 재시도하지 않고 해당 원인을 봉인한다.
