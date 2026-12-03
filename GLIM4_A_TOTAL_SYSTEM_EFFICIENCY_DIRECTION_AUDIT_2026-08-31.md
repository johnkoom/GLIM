# GLIM4-A 총시스템 효율 방향 감사

날짜: 2026-08-31  
판정: `VALID_ENGINEERING_BRANCH__USER_GOAL_LOCKED__DCL_V2_SEALED_RESOURCE_FAIL`

현재 체크포인트: DCL V1은 512 MiB 정적 하한 실패로 실행 전 폐기했다. DCL V2는 TRUE 1M을
정확히 한 번 실행했으나 Job peak `469,925,888 B`가 고정 448 MiB hard gate를 `163,840 B`
넘어 `DCL_V2_1M_CLOSED`로 봉인됐다. output은 없고 result만 남았다.

## 사용자 방향

대규모 장부를 허용하되 GLIM bit의 overlap·binary choice·합법 실행 구조로 장부를 압축하고,
작은 학습 파라미터와 직접 조회로 Transformer보다 총용량·속도·전력을 줄이는 방향을 감사한다.

## 현재 사실

| 항목 | GLIM4-A | T64 | 판정 |
|---|---:|---:|---|
| 100M BPC | 3.682599 | 3.245217 | GLIM 열세 0.437382 |
| 100M 배포 저장 | 78,156,364 B | 약 41.89 MB | GLIM 약 1.87배 |
| GLIM lookup | p95 6.533 us | 직접 비교 없음 | 전체 속도 미확인 |
| 전력/문자 | 미측정 | 미측정 | 미확인 |

맞음:

- 100M 원 장부 `504,175,185 B`를 exact SDTL+RPPER `78,156,364 B`로 줄였다.
- 41,313,682개 row와 mixed address/posterior query가 exact다.
- 1M에서는 GLIM4-01 BPC 4.997555가 T64 5.290300보다 좋았다.
- trainable parameter만 보면 매우 작게 만들 수 있다.

틀림:

- 장부를 빼고 parameter만 세어 작은 모델이라고 주장하는 것.
- 현재 압축만으로 100M Transformer 품질·총용량·속도·전력을 이겼다는 것.
- lookup p95를 전체 문자 생성속도로 부르는 것.

미확인:

- 1M~2M 저데이터 구간에서 장부 포함 품질·용량·속도·전력 Pareto 우위.
- exact scalable Write와 전체 legal projection을 붙인 end-to-end 비용.
- 추가 exact compiler가 41.89MB 아래로 총배포량을 내릴 수 있는지.

## 남은 실제 부품

frozen 저장·Read는 1M→100M에서 통과했지만 raw corpus에서 drop-free 장부를 만드는 Write는 1M DSW만
통과했다. 현재 100M 장부는 기존 hash의 drop 969,825건을 포함한 checkpoint를 exact 압축한 것이다.

DSRW와 BSEW는 exactness가 아니라 1M peak RSS `824,397,824 B`, `838,295,552 B`로 봉인됐다.
rail 수, shard 수, sort 종류, gate를 바꿔 재시험하지 않는다.

## 새 종이후보: DCL

`DCL = Distributed Count Ledger`

통과한 DSW를 corpus chunk별 exact summary로 만들고, summary를 결합법칙으로 합성한다. 전체 raw event
배열이나 하나의 mmap을 만들지 않는다.

```text
State(X):
  모든 unique context64의 (n0,n1), singleton 포함
  order20/global counts
  bit length, first64, last64

Write:
  chunk 안 GLIM bit 사건을 DSW로 drop 없이 정렬 집계

Compose(A,B):
  sorted row를 streaming union하며 count 합산
  A.last64 + B.first64로 B 앞부분의 누락된 cross-boundary 사건 최대 64개 재생
  head/tail/length capsule 갱신
  global merge가 끝나기 전 count=1 삭제 금지

Read:
  mutable summary에서는 exact count, freeze 뒤 SDTL+RPPER

Credit:
  기존 KT next-bit likelihood

LegalOutput:
  canonical GLIM prefix-free trie exact normalization
```

### 비동형 차이

- DSRW/BSEW: 전체 사건열을 한 프로세스의 rail/mmap에 materialize한다.
- DCL: chunk별로 먼저 exact aggregate한 뒤 associative summary만 merge한다.
- 새 검증대상은 sort knob가 아니라 `Compose(State(A),State(B)) = State(A++B)`다.

단, 외부 run을 raw event 그대로 저장·merge하면 DSW/BSEW 수리판이므로 금지한다.

## 가장 싼 반례

동일 1M bitstream을 2·4·불균등 chunk로 나눠 DCL 합성 결과를 기존 단일 DSW와 비교한다.

필수 exact 항목:

1. keys/zero/one/overflow/order20/global/stats 전 배열 byte-identical
2. 4개 chunk의 순서보존 Catalan 5개 결과 hash identical
3. 모든 경계의 cross event 수와 one-pass event multiset identical
4. singleton 조기삭제 0
5. drop 0
6. peak RSS `<512 MiB`

하나라도 실패하면 10M을 열지 않는다.

## 총시스템 승리 계약

parameter 수가 아니라 다음을 전부 센다.

```text
total deployed bytes
  = trainable/frozen parameter
  + exact ledger
  + address/rank/select index
  + backoff/compiler table
  + runtime mandatory buffer
```

최종 비교는 같은 held-out에서 다음 네 축을 따로 통과해야 한다.

1. 품질: BPC와 장문맥 평가
2. 총용량: 위 total deployed bytes
3. 속도: legal character probability 또는 생성 chars/s end-to-end
4. 전력: 같은 장치의 joule/character

현재 DCL은 공학 파이프라인 후보일 뿐 BPC를 바꾸는 새 예측법칙은 아니다.

## GOAL 경계

사용자가 2026-08-31에 `GLIM4-A 총시스템 효율` 방향으로 명시 전환했다. 새 권위 목표는
`GLIM4_A_TOTAL_SYSTEM_EFFICIENCY_GOAL_2026-08-31.md`다. DCL은 이 공학 GOAL 안에서만 진행하며,
GLIM-P 의미기관 성공으로 확대하지 않는다.
