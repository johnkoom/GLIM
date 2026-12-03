# GLIM4-P 연속탐색 Cycle 91 — LCC keyless 장부의 Transformer 메모리 ceiling

작성일: 2026-08-29  
대상: `GLIM4-01/LCC + RAPI-SR`  
상태: `KEY_REMOVAL_ALONE_IS_4_15X_TOO_LARGE__VALUE_QUOTIENT_AND_NONLOCAL_GAIN_BOTH_REQUIRED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
질문:
  이미 성공한 100M LCC에 Cycle87의 keyless succinct retrieval과
  Cycle90의 GLIM proper-part quotient를 붙일 이론적 여지가 있는가?

반복방지:
  LCC threshold, dtype, table order, suffix length를 다시 튜닝하지 않는다.
  저장된 권위 결과의 byte 회계만으로 필요한 새 불변량의 크기를 계산한다.
```

## 권위 상태

100M TRUE LCC는 exact probability를 보존하면서 다음을 달성했다.

```text
live long rows             41,313,682
layout                     uint64 key + uint16 zero + uint16 one
long bytes                 495,768,768
short-table bytes            8,388,608
resident bytes             504,173,777
fresh-tail BPC                   3.492630
```

같은 100M/format에서 TRUE는 SHUFFLE보다 `+0.085248 BPC`, TOKEN보다
`+0.107285 BPC` 좋았다. 따라서 canonical GLIM의 local 장부 소유권은 이미 gate를 넘었다.

비교 T64 Transformer checkpoint는 `41,889,527 bytes`다. 40M T64의 BPC `3.492495`는
100M LCC `3.492630`과 거의 같지만, LCC는 데이터 2.5배와 저장공간 약 12배를 쓴다. 이는
동일 train-size 승리 주장이 아니라 메모리 crossover의 크기를 보는 참고점이다.

## key를 완전히 없앤 최선의 고정폭 상한

Cycle87의 static retrieval이 모든 64-bit key를 공짜로 없앤다고 낙관해도 두 uint16 count는
남는다.

```text
count value bytes
  = 41,313,682 * 4
  = 165,254,728

keyless total including short table
  = 165,254,728 + 8,388,608
  = 173,643,336 bytes
```

따라서 최대 고정폭 압축은

```text
504,173,777 / 173,643,336 = 2.9035x
```

이고, 그래도 T64 checkpoint보다

```text
173,643,336 / 41,889,527 = 4.1453x
```

크다. 즉 **주소 key 제거만으로는 작은-parameter 큰-장부 설계를 Transformer 크기로 내릴 수
없다.**

이 계산은 known-key retrieval이 LCC의 miss까지 공짜로 판별한다고 둔 의도적인 낙관상한이다.
실제 exact LCC는 미등록 long context에서 short backoff를 해야 하므로 exact membership가
필요하다. 그 집합정보 하한은 Cycle92에서 별도로 강화한다.

## 필요한 value 정보량 관문

short table을 그대로 둔 채 T64 checkpoint 안에 들어가려면 long-row value와 retrieval
overhead가 쓸 수 있는 평균 budget은

```text
(41,889,527 - 8,388,608) * 8 / 41,313,682
= 6.4871 bits/live-row
```

뿐이다. short table도 없앤 절대 낙관상한조차 `8.1115 bits/live-row`다.

현재 고정폭 count pair는 `32 bits/live-row`이므로 다음 둘 중 하나가 필수다.

```text
A. actual count-pair entropy + exact retrieval overhead <= 6.49 bits/row
B. GLIM proper-part quotient로 distinct value rows 자체를 크게 줄이고 예외만 저장
```

A의 실제 엔트로피는 현재 권위 결과에 기록되지 않아 미확인이다. 단순 uint8/양자화 재실험은
LCC 인접 튜닝으로 이미 금지돼 있고 exact probability도 잃는다. B는 Cycle90의
`g+e+B_q/...<m` 조건을 만족하는 비국소 자연 class가 있어야 한다.

## 품질 관문은 별도로 남는다

저장만 12.0358배 줄여도 100M matched T64의 장거리 우위는 사라지지 않는다.

```text
100M stored far-heldout:
  GLIM4-01          3.682599 BPC
  T64               3.245217 BPC
  T64 advantage     0.437382 BPC
```

평가 slice가 LCC fresh-tail과 다르므로 두 표의 BPC를 직접 섞지 않는다. 확실한 사실은 기존
LCC가 exact local predictor를 압축했을 뿐 새 장거리 State/Read를 추가하지 않았다는 것이다.

따라서 READY 후보는 동시에 다음 두 독립 조건을 만족해야 한다.

```text
storage:
  total deployed bytes <= matched Transformer bytes

prediction:
  fixed LCC base 위 nonlocal module 단독 TRUE-SHUFFLE/TOKEN
  incremental ownership >= 0.03 BPC
```

## 여섯 메커니즘 감사

```text
State:       LCC local table + keyless value retrieval
Write:       observed suffix-successor count
Compose:     count-table merge/recount
Read:        exact suffix lookup/backoff
Credit:      local next-bit count likelihood
LegalOutput: prefix-free GLIM projection
```

keyless backend은 State의 물리표현만 바꾸며 Write/Read 의미는 기존 exact suffix 장부와 같다.
address/value binding과 inverse nonlocal query는 추가하지 않는다. 그러므로 독립 알고리즘
후보가 아니라 새 후보가 넘어야 할 storage ceiling이다.

## 근본·형식·공학 판정

```text
근본:
  canonical GLIM local bit context가 matched controls보다 실제로 좋다.

형식:
  key를 없애도 value entropy는 남는다.

공학:
  parameter 수는 거의 0으로 만들 수 있지만 현재 총장부는 T64보다 크다.

필수 새 발명:
  <=6.49 bits/row의 법칙공유 또는 row quotient와 별도의 비국소 query state.
```

## 판정

```text
맞음:
  큰 장부 + 극소 parameter는 이미 실현 가능하다.
  GLIM local 장부는 matched controls보다 품질이 좋다.

틀림:
  keyless retrieval만 붙이면 Transformer보다 작은 전체 모델이 된다.

미확인:
  exact value entropy가 6.49 bits/row 이하로 내려간다.
  비국소 GLIM quotient가 row 수와 BPC를 동시에 개선한다.
```

최종 상태는
`NO_READY__SUCCINCT_KEYS_ARE_INSUFFICIENT_WITHOUT_VALUE_LAW_AND_NONLOCAL_STATE`.

코드·학습·GPU는 열지 않는다. 다음 탐색은 일반 압축기법이 아니라, count value를 공유하면서
동시에 비국소 query를 만드는 하나의 natural law가 있는지에만 집중한다.

## 내부 근거

- `GLIM4_LCC_ONE_EXPERIMENT_100M_20260826.json`
- `GLIM4_LCC_TRAIN_ONLY_CAPACITY_100M_20260826.json`
- `GLIM4_LCC_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_01_TRANSFORMER_MATCHED_SCALING_판정.md`
- `GLIM4_01_TRANSFORMER_FAR_HELDOUT_100M_RESULTS.json`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE87_RAPI_SUCCINCT_LEDGER_ACCOUNTING_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE90_STRUCTURED_JAMO_LEDGER_QUOTIENT_2026-08-29.md`
