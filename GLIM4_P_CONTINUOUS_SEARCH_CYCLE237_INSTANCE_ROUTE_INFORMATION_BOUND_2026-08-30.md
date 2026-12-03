# GLIM4-P 연속탐색 Cycle 237 — 동시 occurrence 선택 route 정보하한

작성일: 2026-08-30  
판정: `NEW_SHARP_GATE__INSTANCE_GATHER_REQUIRES_QUERY_ROUTE_INFORMATION_NEAR_LOG2_ACTIVE_CANDIDATES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU_EXPERIMENT = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 정리

현재 query가 `m`개의 active occurrence 중 정답 index `R`을 골라야 하고 `R`이 균등하다고 하자.
query에서 계산되는 route evidence를 `Q`라 하고 선택오류가 `epsilon` 이하면 Fano 부등식으로

```text
I(R;Q) >= log2(m) - h2(epsilon) - epsilon log2(m-1)
```

이다. exact Gather면 `epsilon=0`이므로 `I(R;Q)>=log2(m)`다. 이 정보는 다음 중 어딘가에 실제로
존재해야 한다.

```text
literal/shared key, ordinal position, stack/turn address,
observed source-query edge, supplied schema, learned shared law
```

finite relation type `Z`가 같다는 사실, roundtrip 일관성, value 보존, 장부 압축은 이 instance index
정보를 추가하지 않는다. 후보목록 크기 `L`을 허용하면 필요한 정보는 대략 `log2(m/L)`로 줄지만
Read가 최소 L개 row를 Aggregate해야 한다.

## 기존 경계와의 관계

- Cycle58은 `n`개 address의 value 전체를 복원하는 state 정보하한이었다.
- Cycle222~225는 source/query common key와 list-decoded route의 support 비용이었다.
- 이번 경계는 **한 시점의 active collision**만으로 query-side 필요정보를 직접 계산한다.

따라서 새 후보는 natural data에서 `m`, route error, list size와 함께 실제
`I(R;Q)` 또는 code length를 보고해야 한다. `pair type accuracy`만 보고하면 탈락한다.

## 여섯 메커니즘 관문

```text
State:       active occurrence value ledger + route-law state
Write:       source occurrence마다 충돌 없는 row 생성
Compose:     row union과 route identity 보존
Read:        Q가 log2(m/L)에 해당하는 evidence로 bounded list Gather
Credit:      next-choice NLL + route bits + list scan + exception bits
LegalOutput: GLIM-C
```

## GLIM 판정

```text
맞음:
  GLIM proper-part가 route code의 일부가 될 수 있다.

틀림:
  canonical bit 입력이라는 사실만으로 현재 query에 log2(m) instance 정보가 생긴다.
  finite role/type 분류가 여러 동시 occurrence의 selective Read를 대신한다.

미확인:
  literal identity·position·parser 없이 서로 다른 source/query 표면에 반복되는
  natural GLIM witness가 이 route 정보를 제공하는가.
```

이후 후보는 `m`, `L`, route evidence bits를 명시하지 않으면 코드 전 즉시 닫는다. 다음 문헌감사는
자연어의 **pointer-like overt agreement/indexing**이 한국어 raw GLIM stream에서 고질량으로 이 정보를
실제로 운반하는지에 한정한다.
