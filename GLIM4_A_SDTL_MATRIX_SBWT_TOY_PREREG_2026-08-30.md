# GLIM4-A/SDTL Matrix-SBWT exact toy smoke 사전등록

날짜: 2026-08-30  
상태: `PREREGISTERED__TOY_EXACTNESS_ONLY`

## 목적

Cycle188의 용량 투영은 실제 codec이 아니었다. 이번 smoke는 node-centric SBWT의 binary
subset-rank 검색으로 임의 k-bit live key와 exact zero/one count를 되찾는 최소 알고리즘만
검증한다.

```text
NEW_NATURAL_TRAINING = NO
VALIDATION = NOT_READ
GPU = NO
SIZE_CLAIM = NO
```

## 구성

live key set에서 predecessor가 없는 source마다 `$`-prefix dummy path를 넣고, 모든 node를
colexicographic order로 정렬한다. 같은 `(k-1)` suffix를 가진 node group의 첫 칸에만 가능한
right-extension `{0,1}` subset을 기록한다.

두 bit row `X0/X1`과 subset-rank로 query를 왼쪽부터 k회 확장한다. 최종 colex rank의 live
marker rank가 exact count row를 고른다. count는 query search와 독립된 random integer pair로
붙여서 주소만 맞춘 우연을 차단한다.

## Gate

- seed `418801`, k=`1..12`, random set 200개.
- 각 set의 전체 `2^k` key를 전부 조회한다.
- 존재/부재, colex rank, zero/one count가 원본과 전부 exact.
- SBWT subset의 전체 1-bit 수가 padded node 수 minus one과 exact.
- packed bit rows와 count를 저장 후 strict load해 같은 전수검사를 반복.
- 하나라도 실패하면 1M/100M codec을 열지 않는다.

이 smoke는 실제 rank directory, 압축 bytes, 100M build memory, latency를 주장하지 않는다.

