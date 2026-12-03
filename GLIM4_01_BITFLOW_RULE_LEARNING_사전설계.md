# GLIM4-01 BitFlow Rule Learning 사전설계

## 질문

GLIM 비트 흐름을 연속 벡터로 사영하지 않고, packed bit state 위의 다음-bit 규칙을
학습할 수 있는가.

## 알고리즘

상태는 최근 `W<=63` bit를 담은 `uint64` shift register다.

```text
H_(t+1) = ((H_t << 1) | x_t) & ((1 << W) - 1)
```

학습기는 다음 형태의 양·음 Boolean clause를 직접 찾는다.

```text
clause(H) = ((H & must_one) == must_one) and ((H & must_zero) == 0)
vote(H)   = number_of_positive_clauses - number_of_negative_clauses
```

`must_one`, `must_zero`는 packed integer mask다. 학습은 train에서 정수 TP/FP 계수만으로
한 개 또는 두 개 literal을 추가하고, calibration split에서 vote별 정수 후속빈도를 센다.
gradient, float shadow weight, embedding, dense hidden state는 없다. float와 log는 마지막
heldout BPC 계산에만 쓴다.

## 01의 경계

01은 숨은 state를 발명하는 최종 LM이 아니다. **관측 bit history 자체를 state로 삼아
Boolean transition/prediction rule을 실제로 학습할 수 있는지**만 반증한다. COPY는 한
literal, XOR는 두 literal conjunction 없이는 풀리지 않으므로 단순 빈도 장부와 구분한다.

## 등록 과제

1. `COPY13`: 13-bit 전 값을 2% 잡음과 함께 예측.
2. `XOR5_17`: 5/17-bit 전 값의 XOR를 2% 잡음과 함께 예측.
3. `GLIM_GRAMMAR`: 합법 가변길이 GLIM 실행어를 이어 붙인 bitstream의 다음 bit.

독립 train/cal/test stream을 사용한다.

## 통과선

```text
COPY13 accuracy >= 0.95 and global-prior BPC gain >= 0.50
XOR5_17 accuracy >= 0.90 and global-prior BPC gain >= 0.50
all masks legal, positive and negative clauses both learned
deterministic rerun hash identical
```

`GLIM_GRAMMAR`는 진단값이며 01의 필수문은 아니다. COPY/XOR를 못 배우면 자연 말뭉치,
GPU, 모델 규모판을 열지 않는다. 통과하면 02에서 숨은 bit-state update rule과 장기
credit assignment를 연다.

## 기존 계열과의 구분

- GLIM3 01/03: bit temporal core가 고정이고 float/STE 판독기를 학습했다.
- GLIM3 34~90: logical forward는 binary지만 float shadow와 backprop으로 weight를 갱신했다.
- GLIM3 712/713: raw bit context별 카운트 장부였고 Boolean rule structure를 학습하지 않았다.
- GLIM3 692/700/701: bit program이 float vector/tensor state를 선택했고 입력 사영 또는
  embedding이 존재했다.

