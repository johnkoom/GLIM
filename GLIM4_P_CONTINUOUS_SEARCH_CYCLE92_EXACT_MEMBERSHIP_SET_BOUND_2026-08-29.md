# GLIM4-P 연속탐색 Cycle 92 — exact LCC membership의 집합정보 하한

작성일: 2026-08-29  
대상: `GLIM4-01/LCC + succinct retrieval`  
상태: `RECONFIRMS_CYCLE54_WITH_EXACT_FORMULA__NOT_A_NEW_FRONTIER_RESULT`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## Cycle91 낙관가정 교정

Cycle91은 모든 uint64 key를 제거하고 known-key value retrieval만 남기는 절대 낙관상한을
계산했다. 그러나 LCC의 query는 등록 key로 제한되지 않는다.

```text
registered long key:
  smoothed long probability 사용

unregistered long key:
  order20 short probability로 backoff
```

따라서 미등록 key에 임의 값을 반환해도 되는 static retrieval은 exact LCC를 구현하지 못한다.
membership false positive 하나만 있어도 원래 short probability 대신 잘못된 long value를 써서
exact probability가 깨진다.

## 정리 — exact sparse membership의 집합정보 하한

universe `U`에서 크기 `n`인 등록 key 집합 `S`를 exact하게 판별하려면 모든 가능한
`n`-원소 집합을 구별해야 한다. 따라서 membership 표현은 최소

```text
bits(S) >= log2 binomial(|U|, n)
```

bit가 필요하다. 이는 hash, trie, MPHF, Ribbon, Boolean circuit 중 어떤 물리표현을 써도 같다.
MPHF가 작은 bits/key를 쓰는 것은 known members에 대한 index만 제공하기 때문이며 exact
nonmember 판별정보까지 공짜로 주는 것이 아니다.

100M LCC에 대입하면

```text
|U| = 2^64
n   = 41,313,682 live long keys
```

이고 `n << |U|`에서 Stirling 근사를 쓰면

```text
log2 binomial(2^64,n) / n
  approximately log2(2^64/n) + log2(e)
  = 40.1426 bits/key

total approximately 1,658,437,718 bits
      approximately   207,304,715 bytes
```

다. 이는 value, short table, rule parameter가 모두 0이라고 가정해도 T64 checkpoint
`41,889,527 bytes`의 `4.9488x`다.

즉 Cycle91의 `keyless total 173.64MB`도 exact sparse-set 비용을 생략한 과도한 낙관치였다.
exact arbitrary key set에서는 membership만으로 이미 Transformer 크기를 넘는다.

## value palette도 이 하한을 없애지 못한다

frozen LCC의 long read는 count pair 자체가 아니라

```text
p(1|k) = (one(k)+0.5)/(zero(k)+one(k)+1)
```

만 사용한다. 따라서 동일한 exact rational probability를 공유하는 row들을 palette ID로 바꾸는
것은 가능하다. 하지만 query `k`가 long palette를 읽을지 short backoff할지를 먼저 알아야 하므로
palette 압축과 membership 하한은 독립적으로 남는다.

approximate fingerprint를 쓰면 membership 비용을 줄일 수 있지만 false positive가 확률함수를
바꾼다. 그것은 exact LCC가 아니라 새 lossy predictor이며 BPC·controls를 새로 통과해야 한다.
기존 dtype·threshold 인접 튜닝으로 몰래 열지 않는다.

## 유일한 탈출 — key 집합 자체가 작은 법칙언어일 때

집합하한은 `S`가 임의의 n-key subset일 때다. GLIM이 이를 깰 수 있는 유일한 정직한 방법은
등록집합을 열거하지 않고 작은 program `L`로 생성·판별하는 것이다.

```text
S = { k in {0,1}^64 : L_GLIM(k)=1 }

bits(L_GLIM) + exception bits
  << log2 binomial(2^64,n)
```

이때 key membership와 value class가 같은 proper-part law에서 함께 나와야 한다. membership만
법칙이고 value가 context마다 다르면 Cycle90/91 value 장부가 남고, value만 공유되고 membership가
임의면 이번 하한이 남는다.

따라서 실제 새 후보의 핵심은 단순 장부압축이 아니라

```text
하나의 GLIM law가
  1. 어느 distant context가 유효한 관계주소인지 판별하고,
  2. 그 주소의 predictive value class를 정하며,
  3. 현재 query에서 같은 class를 다시 계산하는 것
```

이다. 이것은 RAPI의 `E/D/H` certificate 병목을 저장정보 하한에서 다시 도출한 결과다.

## 여섯 메커니즘과의 관계

```text
State:       L_GLIM rule + exceptions + short base
Write:       새 관측이 L의 class law 또는 exception을 갱신
Compose:     law가 두 occurrence의 address/value class를 합성
Read:        query에서 L(k)를 계산해 long value 또는 backoff 선택
Credit:      heldout NLL + bits(L) + exception/membership bits
LegalOutput: GLIM-C exact projection
```

형식은 후보 껍데기만 제공한다. 현재 natural `L_GLIM`은 없다. raw suffix를 그대로 외우면
`L`의 circuit/exception 크기가 집합정보로 돌아가고, morphology rule만 쓰면 Cycle74의 local
scope 실패로 돌아간다.

## matched 사전관문

새 `L`이 나타날 때만 다음을 요구한다.

```text
bits(L_TRUE)+exceptions_TRUE < membership+value bits of SHUFFLE/TOKEN
natural support >= 5%
fixed LCC base 위 nonlocal-only increment
TRUE-SHUFFLE >= 0.03 BPC
TRUE-TOKEN   >= 0.03 BPC
```

같은 key 수만 맞추고 set-description bits를 세지 않는 실험은 금지한다.

## 판정

```text
맞음:
  trainable parameter를 거의 0으로 옮기는 것은 가능하다.

틀림:
  exact LCC key를 known-key retrieval로 공짜로 없앨 수 있다.
  작은 probability palette만으로 전체 장부가 작아진다.

미확인:
  자연 비국소 predictive key set과 value를 함께 생성하는 작은 GLIM law가 존재한다.
```

## 반복방지 정정

동일한 41,313,682-key 집합하한과 `197.70 MiB`, T64 대비 `4.95x` 결론은 Cycle54에 이미
기록돼 있었다. 이번 문서는 known-key retrieval과 exact membership의 차이를 더 명시적으로
전개했지만 새 하한을 최초 도출한 것으로 세지 않는다.

최종 상태는
`DUPLICATE_BOUND_CAUGHT__CYCLE54_RECONFIRMED_NOT_REOPENED`.

코드·학습·GPU는 열지 않는다. 다음 문헌감사는 sparse value retrieval이 아니라
`membership + value + inverse query`를 하나의 작은 symbolic law로 만든 자연 예측계만 본다.

## 내부 근거

- `GLIM4_LCC_ONE_EXPERIMENT_LOCAL.py`
- `GLIM4_LCC_ONE_EXPERIMENT_100M_20260826.json`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE87_RAPI_SUCCINCT_LEDGER_ACCOUNTING_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE90_STRUCTURED_JAMO_LEDGER_QUOTIENT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE91_LCC_KEYLESS_LEDGER_CEILING_2026-08-29.md`
