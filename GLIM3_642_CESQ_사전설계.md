# GLIM3-642 CESQ 사전설계

작성일: 2026-08-23

## 질문

기존 GLIM2/3 이진 몸체는 각 시점의 활성값을 독립적으로 `sign/round`해 양자화
오차를 즉시 버렸다. 이 오차를 시간축 누적량으로 보존하는 **인과 누적 오차성형
양자화(Causal Error-Shaped Quantization, CESQ)** 가 같은 파라미터의 독립
양자화 몸체보다 자연 LM을 확실히 개선하는가?

이 판은 주소장부, frozen residual, GLIM 거리, C/J/T 출력분해, cache, matrix-state
변형이 아니다. raw GLIM58에서 시작해 몸체의 잔차 갱신 법칙 자체를 바꾼다.

## 연산

블록의 float 잔차 제안 `d_t`를 학습 가능한 양수 scale `a`로 정규화한다.

```text
u_t = tanh(d_t / a)                         # -1 .. +1

IND: z_t = round_STE(u_t)

CESQ:
  n_t = round_STE(sum_{i<=t} u_i)
  z_t = n_t - n_{t-1}

x_t <- x_t + a * z_t
```

`CESQ`는 전체 prefix에 대해 다음을 구조적으로 보장한다.

```text
abs(sum_{i<=t}(u_i-z_i)) <= 0.5
```

즉 시점별로 버려진 오차를 다음 시점의 펄스로 갚는다. `cumsum`과 차분만 써서
훈련은 완전 병렬이며, 미래 토큰을 읽지 않는다. `u_t in [-1,1]`이므로 배치된
펄스는 원칙상 `{-1,0,+1}`이다.

## 기존 실험과 경계

- GLIM3-10/12는 frozen body의 최종 후보 선택에 출력 debt를 붙였다.
- GLIM2 QAT와 GLIM3 body는 위치별 독립 sign/round였다.
- 642는 모든 attention/FF 잔차를 처음부터 CESQ로 공동학습한다.
- 641의 erase/write matrix recurrence나 외부 공개 코드는 사용하지 않는다.

## 1차 계약

- 입력: raw GLIM58, joint token softmax.
- 몸체: H256, 4층, T256 causal Transformer scaffold.
- 팔 IND/CESQ: 파라미터, 초기값, 배치순서, LR, 데이터, 평가창 완전 동일.
- FLOAT: 양자화 세금의 상한 진단만 하며 승자 판정에는 쓰지 않는다.
- 외부 pretrained model/weight/embedding/teacher 없음.
- self-test: 미래변경 prefix 불변, prefix error bound, pulse alphabet, finite gradient.
- smoke 뒤 300-step paired death gate. `IND-CESQ >= 0.030 BPC`만 1K로 승격.
- 1K 생존 뒤에만 Q3/BWN weight, 50M, 3시드, 4x 기울기를 연다.

## 반증

- 속도: Transformer 대비 0.7배 미만이면 구현 실패로 종료.
- 펄스가 ternary를 벗어나거나 prefix bound가 깨지면 수학 실패.
- 300 step에서 +0.030 미만이면 scale/threshold 사후튜닝 없이 종료.
- CESQ가 살아도 matched random58 입력과 동점이면 범용 양자화 엔진이지 GLIM
  구조 소유권은 아니다. 소유권은 몸체 생존 뒤 별도 true/shuffle 판에서만 묻는다.

