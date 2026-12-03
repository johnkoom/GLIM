# GLIM4-01 Shared Operator causal decomposition 사전설계

## 목적

Shared Operator Flow의 `COPY32=0.708923` 실패를 `성능 부족`으로 뭉개지 않고,
입력 bit가 32번의 상태전이를 건너는 정확한 위치에서 원인을 분리한다. 이 판은 새 언어
모델이나 성능 승격판이 아니다.

## 필수 계산

`COPY32`가 요구하는 계산은 다음 하나다.

```text
입력 x_t -> 주소가 보존되는 33칸 운반 -> 출력 시점 t+32에서 x_t 판독
```

Shared Operator는 별도 주소 없이 같은 연속 state 전체에 매 bit 저랭크 변환과 RMS 정규화를
반복한다. 단일 가설은 **COPY32 실패의 직접 원인이 판독기가 아니라 state 안의 bit 운반
경로가 학습되지 않은 것**이라는 주장이다.

## 인과 분해

숫자 변경 없이 네 항목만 측정한다.

1. `EXACT_TAPE_EXACT_READ`: 33칸 손실 없는 bit tape에서 32번 전 bit를 직접 읽는다.
2. `EXACT_TAPE_LEARNED_READ`: 같은 tape는 고정하고 선형 판독기만 원본과 같은
   AdamW/1,200 step으로 학습한다.
3. `SHARED_OPERATOR_REPRODUCTION`: 원본 state128/rank32/batch256/sequence96/
   AdamW 1e-3/1,200 step을 그대로 재현하고 독립 test를 저장한다.
4. `FROZEN_STATE_LINEAR_PROBE`: 학습된 Shared Operator state를 고정한 뒤, lag1..64의
   과거 bit를 최적 선형 probe로 복원한다. 이는 원본 readout이 실제로 사용할 수 있는
   정보의 상한 진단이다.

추가로 한 bit만 뒤집은 두 입력의 state/logit 차이를 lag별로 측정해 정보 영향이 어디서
사라지는지 기록한다.

## 봉인 판정

- exact tape 직접 판독 정확도는 `1.0`이어야 한다.
- exact tape 학습 판독은 test `>=0.98`이어야 한다.
- 원본 step1200 fresh-batch 정확도는 기존 `0.708923 +/- 0.03` 안에서 재현돼야 한다.
- Shared Operator test가 `<0.98`이고 frozen-state lag32 probe도 `<0.98`이면
  `CONFIRM_STATE_TRANSPORT_FAILURE`다.
- Shared Operator test는 `<0.98`이지만 lag32 probe가 `>=0.98`이면
  `CONFIRM_JOINT_READOUT_OPTIMIZATION_FAILURE`다.
- exact tape 판독이 실패하거나 원본 실패가 재현되지 않으면 진단 자체를 무효화한다.

이 판 뒤에도 hidden/rank/step/lr을 조정하지 않는다. 결과가 state transport면 다음 구조는
기억 물리를 학습시키지 않고 정확 운반을 구조로 제공해야 한다. 결과가 readout이면 state
몸통을 바꾸지 않고 학습 결합만 새로 설계한다.

