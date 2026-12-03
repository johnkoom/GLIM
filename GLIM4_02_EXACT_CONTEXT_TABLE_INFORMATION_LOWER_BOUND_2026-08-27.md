# GLIM4-02 exact context-table 정보하한 감사

## 판정

`EXACT_KEY_COMPRESSION_CANNOT_REACH_TRANSFORMER_SIZE__STATE_GENERALIZATION_REQUIRED`

## 입력 사실

- 100M TRUE LCC live order64 contexts: `41,313,682`.
- 현재 strict checkpoint: `504,176,539 B`.
- matched T64 Transformer checkpoint: `41,889,527 B`.

## 키 집합 자체의 하한

64-bit 전체 우주 `U=2^64`에서 서로 다른 `n=41,313,682`개 key의 집합을 exact하게
표현하려면 최소

```text
log2 binomial(U,n) ~= 1,658,438,616 bits
                      = 207,304,827 bytes
                      = 197.70 MiB
                      = key당 40.1426 bits
```

가 필요하다. 이것은 count, overflow, grammar, index를 **하나도 넣기 전**이며, 키 집합만
T64 전체 checkpoint의 `4.95배`다.

## 의미

- uint64 delta, Elias-Fano, minimal perfect hash를 잘 만들어도 exact 집합의 정보하한은
  사라지지 않는다.
- count value 압축은 추가 절약을 만들 수 있지만 41.9MB급에는 도달할 수 없다.
- fingerprint/quotient filter로 하한 아래로 가면 false positive를 허용한 approximate
  model이며 exact LCC의 연장이 아니다.

따라서 GLIM4-01의 sorted key를 더 예쁘게 포장하는 일은 저장공학일 뿐, Transformer급
모델 크기를 만드는 해법이 아니다.

## 다음 불변량

필요한 것은 key 압축이 아니라 **context 수 자체를 줄이는 학습 가능한 일반화**다.

```text
41.3M exact histories
 -> 작은 수의 predictive equivalence classes
 -> 같은 class 안 histories의 heldout future distribution이 실제로 같아야 함
```

그러나 기존 predictive quotient/Boolean automaton/flat-product 실험은 canonical GLIM이
그 class를 특별히 작게 만든다는 증거를 내지 못했다. 그러므로 다음 후보는 새 encoding이
아니라, 자연 예측오차로 class를 만들고 깨는 **비장부형 predictive-state 학습법**이어야 한다.

## 결정

exact key packing, delta width, uint8 count, table order 튜닝은 새 실험으로 열지 않는다.
다음 연구문은 `작은 predictive state가 어떤 충돌을 허용하고도 장거리 관계를 보존하는가`로
고정한다.

## 근거

- `GLIM4_LCC_ONE_EXPERIMENT_100M_20260826.json`
- `GLIM4_LCC_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_01_TRANSFORMER_MATCHED_SCALING_RESULTS_V2.json`

