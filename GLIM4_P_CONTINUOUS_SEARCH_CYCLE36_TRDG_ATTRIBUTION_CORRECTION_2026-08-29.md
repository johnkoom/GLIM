# GLIM4-P 연속 이론탐색 36차 — TRDG 귀속 교정

작성일: 2026-08-29  
상태: `CYCLE_36_ATTRIBUTION_CORRECTED__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_36
```

## 재검사 대상

저장 결과 중 관계축의 큰 수치였던 TRDG의 SHUFFLE 대비 `+0.074022 BPC`를 새 동적
상태의 자연 하한으로 다시 사용할 수 있는지 검사했다.

## 확인된 구조

TRDG는 인접 한글 음절의 초·중·종 modular delta를 세 단계 chain으로 부호화한다.
heldout 관계 사건은 `960,845`, 그중 직전 관계를 조건으로 쓰는 사건은 `510,850`이다.
그러나 저장 결과는 전체 chain code length만 보고하며, 다음을 분리하지 않는다.

```text
global triadic marginal/within-event gain
previous-relation conditional-state gain
```

따라서 전체 `+0.074022`를 직전 관계 상태가 만든 이득으로 귀속할 수 없다. TOKEN arm과
공통 local baseline도 없어 cycle 34의 증분 모듈 소유권 식을 적용할 수 없다.

같은 관계법칙 계열의 후속 1M 감사에서는 canonical relation module의 local 대비 고유분이
TRUE `0.026715`, SHUFFLE `0.024593`, 차이 `+0.002122 choice-BPC`였고 canonical 적용
비율도 `7.94%`뿐이었다. 이는 TRDG의 표면 관계열이 조금 더 압축된다는 사실과,
GLIM 고유 동적 관계상태가 큰 예측이득을 만든다는 주장이 서로 다름을 확인한다.

## 봉인

1. TRDG `+0.074022`를 새 상태 후보의 보수 하한으로 쓰지 않는다.
2. relation stream의 total code-length 차이를 nonlocal state ownership으로 읽지 않는다.
3. triadic chain, BDD, Boolean rule compression으로 같은 관계열을 재포장하지 않는다.
4. 새 관계상태는 local/global prior를 뺀 증분과 TRUE/SHUFFLE/TOKEN 세 대조를 모두 내야 한다.

## 판정

`TRDG_IS_A_RELATION_CODE_SIGNAL_NOT_A_VERIFIED_NONLOCAL_STATE_SIGNAL`

연구는 종료하지 않는다. 코드·학습·GPU 관문만 닫은 채, 장부가 아닌 비동형 상태
불변량 탐색을 계속한다.

## 근거

- `GLIM3_688_GRDC_CONTEXT_AUDIT.json`
- `GLIM3_689_TRDG_AUDIT.json`
- `GLIM3_689_TRIADIC_RELATIONAL_DELTA_GRAMMAR_AUDIT.py`
- `GLIM4_02_REUSABLE_RELATION_LAW_MASS_POST_AUDIT_2026-08-28.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE34_INCREMENTAL_OWNERSHIP_REAUDIT_2026-08-29.md`
