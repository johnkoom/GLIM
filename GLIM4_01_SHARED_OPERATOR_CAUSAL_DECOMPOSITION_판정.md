# GLIM4-01 Shared Operator causal decomposition 판정

판정: `CONFIRM_STATE_TRANSPORT_FAILURE`

- 33칸 exact tape 직접 판독: `1.000000`
- 같은 tape에서 판독기만 학습: test `1.000000`
- Shared Operator step1200 재현: `0.708740` (기존 `0.708923`)
- Shared Operator 길이256 독립 test: `0.553824`
- 동결 state의 lag32 최적 선형 probe: `0.606293`

lag32 bit를 뒤집으면 학습 길이 끝에서 state RMS가 `0.253382`, logit이 `1.192650`
변했다. 따라서 bit 영향이 완전히 사라진 것은 아니다. 모델은 훈련된 96-step 궤적 안에서
lag32 신호를 만들었지만, 그 신호를 **길이가 늘어나도 같은 주소로 유지되는 상태**로 만들지
못했다. 판독기 자체는 exact tape에서 완전히 학습됐으므로 직접 병목이 아니다.

근본 원인은 입력 bit를 보존하는 슬롯·이동 규칙·불변량 없이, 같은 연속 state를 매 step
저랭크 변환과 RMS 정규화로 다시 섞은 것이다. 학습기가 예측법뿐 아니라 기억의 물리와
주소까지 동시에 발명해야 했고, 결과는 reset 길이에 의존하는 근사 궤적이 됐다.

`rank/hidden/step/lr` 조정은 이 원인을 고치지 않으므로 금지한다. 다음 가설은 임의 길이에서
bit 운반이 정확함을 먼저 구성하고, 학습은 무엇을 보존하고 어떤 GLIM 관계를 읽을지만 맡겨야
한다. 단, 기존 exact tape + STE router 재탕 여부를 먼저 제거한 뒤에만 새 실험을 연다.

## 근거

- design: `GLIM4_01_SHARED_OPERATOR_CAUSAL_DECOMPOSITION_사전설계.md`
- audit: `GLIM4_01_SHARED_OPERATOR_CAUSAL_DECOMPOSITION_AUDIT.py`
- result: `GLIM4_01_SHARED_OPERATOR_CAUSAL_DECOMPOSITION.json`
- result SHA256: `b704758e15fdcea17f5f641e3d4806907fe05890583fdb471f05225130017252`
