# GLIM4-02 Learning-State Machine 이론 관문

작성일: 2026-08-27  
판정: `OPEN_ONE_SYNTHETIC__KNOWN_MODEL_AS_STATE_PRINCIPLE__GLIM_ALGORITHM_NOT_YET_PROVEN`

## 0. 판정

다음 합성검증 하나는 열 가치가 있다. 단, `state 자체를 작은 학습기로 둔다`는 원리는
이미 TTT와 Titans가 발표했다. 따라서 이것만 구현하고 GLIM 발명이라고 부르면 틀리다.

열리는 연구문은 더 좁다.

```text
GLIM의 합법 bit program을 입력·온라인 학습표적·공동출력으로 동시에 사용하면,
고정 벡터/스파이크 상태가 잃은 주소-내용 결속과 미관측 성분조립을
하나의 runtime learner에서 함께 해결할 수 있는가?
```

이 문을 통과해야만 별도 GLIM update rule을 발명할 기반이 생긴다.

## 1. 왜 기존 성공·실패에서 이 후보가 나오는가

- RWKV는 상태가 vector라 싸지만 여러 관계가 겹친다.
- xLSTM은 상태가 matrix라 query 가능한 관계 수가 늘어 성공했다.
- PLSB/GRBE는 지속 상태로 비트를 운반했지만 additive mixture가 marker-source 결속을 잃었다.
- exact BPTT도 결속을 복구하지 못했으므로 gradient 길이보다 state 표현력이 먼저다.
- 489A observed-successor cache는 query와 관측 value가 있으면 자연 이득이 난다는 양성증거다.
  그러나 외부 cache이고 frozen hidden에 의존했다.

따라서 다음 차수는 더 큰 vector/tensor가 아니라 `관계를 저장하는 함수 자체가 runtime
state`인 경우다.

## 2. 외부 선행원리와 신규성 경계

- TTT: hidden state를 linear model 또는 MLP의 weights로 두고 self-supervised gradient step으로
  갱신한다. <https://arxiv.org/abs/2407.04620>
- Titans: surprise·momentum·forgetting을 가진 deep neural memory를 test time에 학습한다.
  <https://arxiv.org/abs/2501.00663>
- DeltaNet: matrix fast weight를 delta rule로 갱신하는 선형 관계기억이다.
  <https://arxiv.org/abs/2406.06484>

따라서 아래는 신규성이 아니다.

- dynamic weight matrix/MLP 자체.
- gradient surprise, momentum, forgetting.
- key-value online fitting.

이번 후보의 지위는 `기존 model-as-state 원리의 GLIM 적합성 ceiling`이다. 여기서 TRUE
소유권이 크고 고정-state 대조가 무너지면, 그때 기존 TTT와 다른 GLIM 전용 학습규칙을
별도로 발명한다. 합성 PASS 전에는 새 이름으로 왕관을 씌우지 않는다.

## 3. 후보 구조: GLSM ceiling

이론 검증용 이름은 `GLIM Learning-State Machine (GLSM)`이다.

### runtime state

고정 hidden vector 대신 작은 2층 binary-program predictor의 weights `W_t`가 state다.

```text
read:    predicted_program = F(W_t, query_program)
write:   W_(t+1) = W_t - eta * grad_W joint_program_loss
forget:  W_(t+1) = rho * W_(t+1) + (1-rho) * W_0
```

write는 source를 관측한 직후 실행한다. 나중 target 오차가 먼 source까지 BPTT로 가기를
기다리지 않는다. query가 들어오면 같은 함수의 forward가 저장된 관계를 읽는다.

### 두 시계

- micro clock: GLIM legal choice path를 읽고 완성 음절을 만든다.
- macro clock: 문자 경계에서만 runtime learner를 한 번 읽고/쓴다.

이로써 CEPS의 choice-clock 혼합을 피한다.

### joint output

독립 58-bit BCE가 아니라 legal GLIM path의 조건부 확률 곱으로 문자 확률을 정의한다.
강제 bit와 불법 path는 확률 정의역에서 제외한다.

## 4. 합성시험이 반드시 어려워야 하는 이유

PLSB와 첫 GRBE처럼 위치로 풀 수 있는 시험은 금지한다.

- marker-source 묶음 위치를 매 episode 무작위화.
- 진짜 source 외에 동일형 distractor 여러 개.
- query marker는 target 뒤가 아니라 source 전에만 관측.
- held-out marker-source 배치와 held-out 초·중 조합을 동시에 평가.
- target은 두 서로 다른 marker가 가리킨 source에서 초성과 중성을 가져와 조립.
- target에서 source 위치나 marker를 역산할 수 없게 split.

이 시험은 `내용선택 + 장거리 운반 + 미관측 GLIM 조립`을 동시에 요구한다.

## 5. 동일예산 팔

1. `GLSM_TRUE`: canonical GLIM program + runtime learner.
2. `GLSM_SHUFFLE`: 길이·빈도·역할 multiset 일치, canonical 대응만 전부 이동.
3. `GLSM_TOKEN`: 같은 bit 수의 임의 고정 code.
4. `NO_UPDATE`: 같은 network, runtime write 금지.
5. `RESET`: target 직전 runtime weights를 초기값으로 복원.
6. `VECTOR_STATE`: 같은 trainable scalar 예산의 additive recurrent state.

모든 팔은 같은 episode, split, outer steps, optimizer, output legal support를 쓴다.

## 6. 사전등록 문턱

- TRUE held-out exact character `>=80%`.
- TRUE가 SHUFFLE/TOKEN/NO_UPDATE/RESET/VECTOR_STATE를 target BPC `>=0.10`씩 이김.
- marker 제거·교환, source 제거에서 각각 `>=0.10 BPC` 악화.
- target 직전 runtime-state reset에서 `>=0.10 BPC` 악화.
- 위치-only probe accuracy `<=55%`.
- held-out layout과 held-out 초·중 pair 모두 train overlap `0`.
- query-before-observe 누출 `0`, strict reload 오차 `<=1e-9`, 모든 값 finite.

한 문이라도 실패하면 이 GLSM ceiling을 닫는다. hidden·LR·epoch·forgetting 튜닝은 하지 않는다.

## 7. 통과해도 아직 아닌 것

- 자연어 우위가 아니다.
- TTT/Titans보다 새 알고리즘이라는 증거가 아니다.
- Transformer/RWKV/xLSTM 우위가 아니다.
- GPU 속도·전력 우위가 아니다.

통과가 주는 것은 하나다. `runtime learner state + GLIM joint program`이 이전 SNN의 결속
실패를 구조적으로 넘을 수 있다는 인과증거다. 그 뒤 전체 실패사를 다시 감사하고, 기존
TTT update와 다른 GLIM 전용 update invariant를 만들 수 있을 때만 자연어로 간다.

## 근거

- `GLIM4_02_SUCCESS_FAILURE_ROOT_CAUSE_AUDIT_2026-08-27.md`
- `GLIM4_02_GRBE_EXACT_CREDIT_CEILING_POST_AUDIT_2026-08-27.md`
- `GLIM4_02_PLSB_VS_RWKV_MATCHED_POST_AUDIT_2026-08-26.md`
- `_glim3_489a_local/glim3_489a_results.json`
- `_glim3_493p_local/glim3_493p_results.json`
- `GLIM4_01_PROGRAM_LOGIT_ORACLE_POST_AUDIT_2026-08-26.md`
