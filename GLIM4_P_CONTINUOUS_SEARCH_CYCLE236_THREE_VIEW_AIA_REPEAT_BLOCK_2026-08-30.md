# GLIM4-P 연속탐색 Cycle 236 — AIA 자연 seed + 세-view 식별 결합 반복차단

작성일: 2026-08-30  
판정: `BLOCKED_REPEAT__THREE_VIEW_CAN_REFINE_AIA_TYPE_DISCOVERY_BUT_DOES_NOT_CREATE_OCCURRENCE_VALUE_QUERY_ROUTING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU_EXPERIMENT = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 회수된 실제 증거

GLIM4-P/AIA-RAPI 1M은 raw 종성 proper-part로 data-defined pair 7개를 만들었고, 상위에는
`를/을`, `는/은`, `가/이`가 실제로 포함됐다. unseen-stem E/D `4,488/4,488`, raw-leaf necessity
`1.0`, nonlocal broadcast mass `85.10%`였다. 따라서 canonical coda가 local surface quotient를
식별한다는 양성은 유효하다.

그러나 `라는/다는`, `만/데`, `리고/이나`, `럼/던` 같은 거짓쌍도 통과했고, 예측상태는
occurrence/value가 없는 sentence-wide pair-ID 집합이었다. 결과는 overall `+0.000886 BPC`,
TRUE-SHUFFLE `+0.0000207`, TRUE-TOKEN `+0.000470`이었다.

## 세-view 수리의 최강형

```text
A = raw coda-conditioned surface pair evidence (C,S)
B = target 전 query-context view Q
C = next legal choice Y
Z = latent function/relation type

P(A,B,C) = sum_z pi_z P(A|z)P(B|z)P(C|z)
```

full-rank·조건부독립이 맞으면 three-view factorization은 두 view만 비교한 AIA보다 Z를 더 잘
식별하고 거짓쌍을 나눌 수 있다. 하지만 얻는 것은 finite type posterior `P(Z|A,B)`다.

같은 Z를 가진 source occurrence가 문장에 둘 이상 있으면 현재 B는 어느 occurrence의 content를
읽을지 결정하지 않는다. Z에 content/occurrence를 넣으면 K가 occurrence 수와 함께 자라 relation
ledger가 되고, A-B-C를 source/query/value 단위로 먼저 정렬하면 필요한 relation site를 입력에서
이미 공급한 셈이다.

## 실패원인 분해

```text
alignment:
  sentence/window 정렬은 가능하지만 source-query pair 정렬은 없음.

scope:
  B를 넣으면 type별 predictive scope는 좁힐 수 있으나 instance address는 없음.

credit:
  next-choice NLL로 Z를 학습할 수 있으나 Cycle108의 query-insensitive broadcast를
  context-conditioned Z-only broadcast로 바꿀 뿐이다.

mass:
  AIA의 높은 85.10%는 모든 미래 site에 뿌린 broadcast mass였으며 selective relation mass가 아니다.
```

## 여섯 메커니즘

```text
State:       finite Z posterior + A/B/C factor tables
Write:       aligned sentence/window triple count; occurrence value row 없음
Compose:     sufficient count addition 또는 finite-state transfer
Read:        P(Y|A,B); 특정 과거 occurrence/value Gather 불가
Credit:      three-view likelihood + next-choice NLL + MDL
LegalOutput: GLIM-C legal branches
```

이는 Cycle108의 Z-only ablation, Cycle176의 occurrence-free latent class, Cycle228의 relation-type
Aggregate와 같은 상태 불변량이다.

## 판정

```text
맞음:
  세-view query 문맥은 AIA 거짓 pair를 줄이고 finite relation type을 더 잘 식별할 수 있다.

틀림:
  pair-type 식별 개선이 occurrence address·content value·inverse query를 만든다.
  AIA의 85.10% broadcast mass를 selective relation coverage로 계산한다.

미확인:
  source와 query가 독립적으로 같은 occurrence route를 계산하는 새로운 raw GLIM witness.
```

three-view rank·K·query-window·suffix 폭을 바꾼 실험은 열지 않는다. 다음에는 latent type이 아니라
**여러 동시 occurrence를 충돌 없이 구별하면서도 literal identity를 요구하지 않는 route code**의
정보하한을 감사한다.
