# GLIM4-02 잔차사건 점과정 단일실험 계약

작성일: 2026-08-27  
상태: `OPEN_ONE_ALGORITHM_GATE__NOT_A_COMPLETED_MODEL`

## 교정된 출발점

GLIM 부호 자체에서 의미주소를 찾지 않는다. GLIM은 복호 가능한 글자 실행문법이고,
의미는 말뭉치 흐름을 예측하는 별도 상태기관이 배운다. 따라서 새 기관의 모든 이득이
TRUE 대 SHUFFLE 차이여야 한다는 예전 하위조건은 폐기한다. 최종 평가는 GLIM 입력·출력을
포함한 전체 품질과 계산비로 한다.

## 단일 가설

싼 하위 예측기가 낸 hard bit를 `h_t`, 실제 GLIM bit를 `b_t`라 두고

```text
e_t = b_t XOR h_t
b_t = h_t XOR e_t
```

로 잔차를 정의한다. `e_t=1`인 위치만 사건시각 `tau_i`로 남기고
`gap_i=tau_i-tau_(i-1)`를 예측한다. 하위 예측기와 gap 열이 있으면 원래 GLIM bitstream은
오차 없이 복원된다.

새 상위 상태는 매 bit가 아니라 사건에서만 갱신한다.

```text
z_i     = Update(z_(i-1), gap_i, phase_i, lower_state_i)
P(gap_(i+1) | z_i, lower_state_i)
```

생성 때도 다음 gap을 먼저 뽑아 그 전까지는 하위 hard path를 실행하고, 사건 위치에서 bit를
한 번 뒤집는다. 따라서 teacher-forcing 전용 probe가 아니라 생성 가능한 marked point
process다.

## 기존 계보와 다른 정확한 한 칸

- 기존 Predictive Error Clock은 매 raw bit에서 오류확률을 계산하고, 최근 오류 이력만
  드물게 바꾼 linear probe였다.
- 이번 판은 다음 오류 **간격 자체의 정규화된 분포**를 한 번에 예측해 상위 recurrent
  연산을 실제로 건너뛸 수 있는지 묻는다.
- BLT의 entropy patch와 넓은 발상은 겹친다. 이 판의 별도 불변량은 hard predictor에 대한
  XOR 잔차와 gap 열이 원문을 정확히 복원한다는 점이다.
- 새 의미기억 원리를 증명하는 판은 아니다. 성공하면 느린 의미기관을 잔차사건 시계에
  올릴 계산 발판만 연다.

## 봉인 실험

- 자료·split·order-20 하위 예측기는
  `GLIM4_01_PREDICTIVE_ERROR_CLOCK_10M.json`과 동일하게 쓴다. 이 하위 장부는 최종 모델이
  아니라 시간변환 ceiling을 재현하기 위한 측정기다.
- `EVENT_JUMP`: 최근 사건 상태만 갱신하고 다음 gap을 예측한다.
- `RAW_STEP`: 같은 trainable scalar 예산의 recurrent state를 매 raw bit 갱신해 다음
  residual bit를 예측한다.
- 같은 train/test 문자, seed, optimizer, epoch, model parameter와 GLIM phase를 쓴다.
- EVENT가 같은 원문에서 더 적은 optimizer step을 쓰는 것은 절약 주장에 포함하며,
  반복학습으로 그 차이를 메우지 않는다.
- target 누출, 문자 ID embedding, 외부 pretrained/teacher는 없다.

## 통과문

1. train·test 원문 복원오류 `0`.
2. `EVENT_JUMP` heldout BPC가 `RAW_STEP + 0.05` 이내.
3. 비싼 recurrent update 수가 RAW의 `<=0.15`.
4. 실제 측정 wall time 또는 분석 MAC이 RAW보다 `>=3x` 작음.
5. strict reload BPC 오차 `<=1e-9`, 전 값 finite.

한 문이라도 실패하면 gap head, hidden, LR, cap을 조정하지 않고 이 축을 닫는다. 통과해도
Transformer/RWKV/xLSTM 우위나 세계 최초를 주장하지 않는다. 그 뒤 전체 실패사를 다시
감사하고, 상위 관계상태를 별도로 설계한다.

## 사전 근거

- 기존 TRUE 오류율 `0.096230`: 이상적 상위 update 비율 약 `9.62%`.
- 최근 8개 오류가 덮는 raw span 중앙값 `70 bit`.
- 기존 고정예산 EVENT probe는 RAW probe보다 `+0.422521 BPC` 좋았다.
- TRUE EVENT 절대 BPC `5.527882`는 SHUFFLE `5.738720`, TOKEN `5.834510`보다 좋았다.

근거:

- `GLIM4_01_PREDICTIVE_ERROR_CLOCK_사전설계.md`
- `GLIM4_01_PREDICTIVE_ERROR_CLOCK_10M.json`
- `GLIM4_01_PREDICTIVE_ERROR_CLOCK_판정.md`
- <https://arxiv.org/abs/2412.09871>
