# GLIM4-P 연속 이론탐색 20차 — 예측오차 anti-unification 환원

작성일: 2026-08-29  
상태: `CYCLE_20_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_20
```

## 후보

실패한 두 예측 trace의 GLIM term을 least-general generalization으로 묶어, 반복 예측오차를
줄이는 변수 있는 term-rewrite law를 만든다.

- State: bounded confluent rewrite rules와 현재 normal form
- Write: 새 GLIM bit를 term에 붙이고 normalization
- Compose: term substitution과 rewrite composition
- Read: legal branch를 붙였을 때의 normal-form 비용/확률
- Credit: rule 전후 next-sequence prequential log loss
- LegalOutput: GLIM-C term만 허용

## 성공 가능 원리

anti-unification은 서로 다른 두 식에서 공통 구조를 보존한 최소 일반화를 계산한다. 따라서
고정 후보법칙을 전부 나열하는 Boolean forest보다 규칙 birth가 명시적이다.

## 순환 의존성

1. GLIM-C의 글자 내부 term만 주면 공통구조는 초중종/bit 형식이며 문장 의미관계가 아니다.
2. 문장·관계 term을 주면 그 term parse와 역할 binding을 먼저 발견해야 한다.
3. raw history 자체를 term으로 주면 어느 두 오차 trace를 generalize할지 조합폭발한다.
4. selector를 search/MDL로 두면 program synthesis 또는 grammar induction이다.
5. selector를 neural controller로 두면 외부 predictor가 의미기관이다.
6. 성공 규칙마다 예외를 저장하면 rule+exception ledger다.

즉 anti-unification은 주어진 표현에서 일반화하는 연산이지, raw bitstream에서 의미 역할과
비교할 사례를 발견하는 State/Write가 아니다.

## 과거 환원

- cycle 15의 predictor program search
- GAST의 latent grammar/program induction
- Nominal Horn/Tsetlin clause learner
- reusable Boolean relation-law의 작은 canonical 고유질량

## 판정

`BLOCKED_REPEAT__ANTI_UNIFICATION_NEEDS_THE_MISSING_TERM_STRUCTURE_AND_SELECTOR`

남기는 조건: 새 학습법은 외부 parse, 정답 action, neural selector 없이 raw GLIM 흐름에서
관계 사건의 birth와 reuse를 유일하게 정해야 한다.
