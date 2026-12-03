# GLIM4-02 Learning-State Machine 실험 전 교정

작성일: 2026-08-27  
판정: `REJECT_BEFORE_CODE__KNOWN_ASSOCIATIVE_MEMORY_PLUS_GLIM_COMPILER`

## 결론

`GLIM4_02_LEARNING_STATE_MACHINE_THEORY_GATE_2026-08-27.md`에서 연 합성시험은 실행하지
않는다. 더 깊게 분해하니 새 알고리즘을 판별하지 못한다.

## 치명적 분해

제안 과제는 정확히 둘로 갈린다.

```text
marker -> source 보관·조회 = associative recall
source 초성 + source 중성 -> target = 고정 GLIM compiler
```

첫 칸은 기존 fast weight, DeltaNet, attention, TTT가 이미 푼다. 선형 fast weight만으로도

```text
M_(t+1) = M_t + value_t key_t^T
read(q) = M_t q
```

가 되어 marker key가 분리되면 source를 바로 복원한다. 둘째 칸은 PLSB와 714가 이미 확인한
canonical GLIM 미관측 조립이다. 두 성공을 붙여 통과해도 새 state algebra가 생긴 것이 아니다.

## 사전계약의 문제

1. `VECTOR_STATE`만 대조하면 additive vector를 일부러 약하게 세운 허수아비 대조다.
2. 필수 대조는 같은 runtime-state 예산의 linear fast weight/DeltaNet인데, 이 팔도 과제를
   통과할 가능성이 높다.
3. TRUE가 SHUFFLE/TOKEN을 이기는 몫은 runtime learner가 아니라 고정 compiler가 소유한다.
4. TTT-MLP가 linear memory보다 좋아도 이는 generic nonlinear associative memory 이득이다.
5. 자연어에는 합성 marker처럼 정답 source의 key가 주어지지 않는다. PCBR/GAST의 query
   부재를 다시 우회한다.

따라서 예상 PASS는 `기존 기억기 + 이미 검증된 GLIM 조립기`의 결합 PASS다. 현재 목표인
새 GLIM 예측 알고리즘의 인과증거가 아니다.

## 남는 가치

state 자체를 모델 weights로 두는 TTT/Titans 계열은 RWKV/xLSTM 이후의 강한 **일반 몸통
후보**다. 장문 scaling 근거도 있다. 그러나 지금 그대로 가져오면 GLIM 발명이 아니므로
이번 목표에서는 benchmark 후보로만 보존한다.

## 다음 허용 조건

다음 가설은 아래 둘 중 하나를 만족해야 한다.

1. associative recall의 key가 외부 marker나 기존 hidden에서 오지 않고, 자연 GLIM 흐름의
   예측오차로부터 스스로 태어나는 식을 제시한다.
2. 같은 generic memory를 실행할 때 canonical GLIM compiler가 TOKEN/SHUFFLE보다 실제
   runtime state·연산·표본 수를 크게 줄인다는 구성적 하한을 먼저 증명한다.

그 전에는 GLSM 코드·GPU·합성 숫자를 만들지 않는다. 또 숫자판만 예쁘게 칠하는 실험이기
때문이다.

## 근거

- `GLIM4_02_LEARNING_STATE_MACHINE_THEORY_GATE_2026-08-27.md`
- `GLIM4_02_PLSB_POST_SYNTHETIC_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_02_GRBE_EXACT_CREDIT_CEILING_POST_AUDIT_2026-08-27.md`
- `GLIM4_01_PROGRAM_LOGIT_ORACLE_POST_AUDIT_2026-08-26.md`
- `_glim3_452p_local/glim3_452p_results.json`
- `_glim3_493p_local/glim3_493p_results.json`
- <https://arxiv.org/abs/2407.04620>
- <https://arxiv.org/abs/2501.00663>
- <https://arxiv.org/abs/2406.06484>
