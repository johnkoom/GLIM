# GLIM4-A RPPER TRUE 100M 판정

날짜: 2026-08-30  
판정: `SUPERSEDED_BY_SDTL_ORDER_INTEGRATION_PASS`

## 실제 결과

```text
rows                         41,313,682
posterior palette               251,238
rare rows                       213,005
value artifact               38,187,999 B
SDTL address+prefix fixed     39,968,558 B
combined                     78,156,557 B
original ELCC               504,175,185 B
combined/source                  15.5019%
reduction from source             84.4981%
reduction vs TVC total            25.7954%
build+verify elapsed               15.122 s
peak RSS                    828,297,216 B
```

512-row block rANS, top-65,535+escape, rare 3-byte local rank, 40-bit rational palette로 4,131만 row를
encode/reload/decode했다. toy와 전 row rank, block stream/rare consumption, palette/model pack, random query가
모두 exact였고 잠근 크기·속도·메모리·시간 gate를 전부 통과했다.

추가 row-read 검증에서 8,192개 reduced KT numerator/denominator가 source count 계산과 전부 같았다.
palette fraction 반환까지 포함한 p50은 `9.184us`, p95는 cold JIT 첫 run을 포함해 `69.269us`였다.
이 수치는 row index 이후 value read이며 SDTL address lookup은 포함하지 않는다.

## 의미

RPPER는 count pair를 복원하지 않고 frozen LCC가 실제 사용하는 exact KT posterior만 보존한다. online
학습은 작은 count delta에 쓰고 offline freeze 때 palette를 재구축해야 한다. 따라서 mutable learner가 아니라
정적 배포 value compiler다.

```text
맞음:
  GLIM bit 장부의 주소는 SDTL, 확률값은 RPPER로 나눠 100M 원본의 15.50%까지 줄일 수 있다.

틀림:
  BPC가 개선됐거나 의미·장거리 relation 알고리즘이 발견됐다는 주장.

미확인:
  SDTL address와 RPPER value를 한 query에 결합한 end-to-end p95.
```

주의: 첫 artifact의 row order는 source key order라 standalone 결과로만 남긴다. 동일 codec의 SDTL colex-order
artifact와 통합검증은 이후 `78,156,364 B`, end-to-end p95 `6.533us`로 통과했다. 최종 권위는
`GLIM4_A_SDTL_RPPER_TRUE_100M_INTEGRATION_VERDICT_2026-08-30.md`다.
