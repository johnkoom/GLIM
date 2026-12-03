# GLIM4 LCC 최종 알고리즘 명세

상태: `SEALED_AND_VERIFIED`

## 알고리즘

`LCC = Live Context Compaction`

1. GLIM executable bitstream의 order20/order64 zero/one count를 기존 방식 그대로 학습한다.
2. 학습을 봉인한 뒤 order64 total count가 1인 row를 삭제한다.
3. 남은 key를 uint64 오름차순으로 저장한다.
4. zero/one은 uint16으로 저장하고 값이 65535 이상인 row만 exact uint32 sidecar에 둔다.
5. 조회에서 key가 없으면 기존 order20 backoff를 실행한다.
6. legal GLIM grammar projection과 모든 probability 식은 변경하지 않는다.

## 정확성 정리

기존 조회식이 `total<2` row를 발견해도 long probability를 사용하지 않고 order20으로
backoff한다. LCC는 그 row를 삭제해 key miss를 만들고 같은 order20으로 backoff한다.
따라서 모든 history에서 원본과 LCC probability가 같다.

40M full fresh-tail 검증 및 raw-stream 7회 benchmark의 최대 출력오차는 실제 `0`이었다.

## 검증 성능

- 40M: `737,155,368 -> 309,835,699 bytes`, BPC 동일
- 100M TRUE: `504,176,539 bytes`, fresh-tail `3.492630 BPC`
- 기존 40M 대비 `+0.119972 BPC`, CI 하한 `+0.078328`
- 100M SHUFFLE/TOKEN 대비 `+0.085248/+0.107285 BPC`
- p50/p95 ratio: `0.9583/0.8904`

## 사용 checkpoint

- 40M TRUE: `GLIM4_LCC_TRUE_40M_PACKED_20260826.npz`
- 100M TRUE: `GLIM4_LCC_TRUE_100M_PACKED_20260826.npz`

100M TRUE SHA256:
`dcd164bb0776096b951f6256eec9f2fdbf7c8a875c56a8bdfaab9071a020caec`

## 주장 경계

동일품질 저장압축과 고정 저장예산 재투자 알고리즘이다. 장거리 의미상태, Transformer 우위,
energy 우위는 주장하지 않는다.

