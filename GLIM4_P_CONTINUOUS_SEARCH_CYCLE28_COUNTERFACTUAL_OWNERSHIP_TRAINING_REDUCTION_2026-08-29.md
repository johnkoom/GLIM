# GLIM4-P 연속 이론탐색 28차 — TRUE/SHUFFLE counterfactual credit 환원

작성일: 2026-08-29  
상태: `CYCLE_28_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_28
```

## 후보

TRUE, matched SHUFFLE, TOKEN을 평가 대조로만 쓰지 않고 학습 안에 넣는다. Boolean rule은
TRUE next-loss를 줄이면서 controls에는 같은 이득을 주지 않을 때만 태어나고 유지된다.

```text
credit(rule) = gain_TRUE(rule) - max(gain_SHUFFLE(rule), gain_TOKEN(rule))
```

이렇게 하면 generic substring 규칙을 버리고 canonical GLIM 고유 법칙만 남길 수 있어 보인다.

## 핵심 반례

닫힌 어휘에서 TRUE와 SHUFFLE은 모두 같은 문자 identity를 가역적으로 표현한다. 충분한 일반
predictor가 학습하는 의미관계는 code permutation에도 보존돼야 한다. 따라서 controls에서
사라지는 효과만 보상하면 다음을 고른다.

- 형태·음운·code-length 같은 canonical surface shortcut
- 제한된 rule budget에서 TRUE가 더 빨리 배우는 sample-efficiency 차이
- 특정 literal 배치에만 맞는 회로

반대로 code를 바꿔도 유지되는 일반 의미관계는 credit 식에서 상쇄된다. 즉 이 목적함수는
GLIM 소유권을 분리하지만, GLIM 고유 **일반 의미기관**을 만드는 목적함수는 아니다.

## 메커니즘 감사

- State: bounded Boolean rule/proof DAG — 기존 계열
- Write: differential credit로 rule birth — 목표함수만 새로움
- Compose: clause/proof composition — 기존 계열
- Read: legal branch vote — 기존 계열
- Credit: 세 arm 차분 — 정의 가능
- LegalOutput: 통과

Write/Compose/Read의 정보보관 방식은 변하지 않는다. 기존 rule learner가 놓친 신호를 고르는
방법일 뿐 arbitrary binding이나 장거리 의미 state가 생기지 않는다.

## 직접증거 경계

- GLIM4-01 TRUE-control 차이는 canonical local/sample-sharing 신호가 있음을 보인다.
- MTT의 GLIM 소유분도 output structural prior에서 나왔다.
- reusable natural relation law의 canonical 고유분은 `0.002122 choice-BPC`뿐이었다.

차분학습은 마지막 수치를 크게 만들 정보원을 추가하지 않는다.

## 판정

`BLOCKED_REPEAT__NEW_CREDIT_OBJECTIVE_WITH_OLD_BOOLEAN_STATE`

counterfactual ownership credit는 이후 모든 후보의 **검증 규칙**으로는 유효하지만 독립 GLIM-P
알고리즘으로 승격하지 않는다.
