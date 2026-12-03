# GLIM4-P 연속탐색 Cycle 152 — 비벡터 상태 후보 3종 환원

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__THREE_CANDIDATES_REDUCE_TO_SEALED_FAMILIES__ACTIVE_SEARCH_CONTINUES`

## 사용자 지시 잠금

```text
목표:
  raw GLIM literal과 합법 실행이 소실되지 않으면서 동적 의미관계를 학습·보존·선택 읽는
  GLIM 고유 일반 예측상태를 만든다.

반드시 지킬 것:
  성공원인의 증거 보존·분리 저장·선택 읽기·시간척도·joint legal output.

하면 안 되는 것:
  vector/embedding/pretrained/teacher, table·cache·program search 재명명, 봉인 가설 튜닝.

이번 허가 범위:
  문헌·수학·기존 결과 감사만. 코드·CPU 학습·GPU 없음.
```

## 후보 A — GLIM-vtree SDD/PSDD

canonical C/J/T parse를 vtree로 두고 history-to-next relation을 sentential decision diagram으로 압축한다.
SDD가 OBDD보다 지수적으로 짧은 함수족이 존재한다는 정리는 맞다.

근거: https://arxiv.org/abs/1601.00501

```text
State: bounded decision-DAG posterior
Write: observed branch의 leaf/count 갱신
Compose: decomposable circuit product/conditioning
Read: current literal 조건부 marginal
Credit: prequential NLL + circuit MDL
LegalOutput: GLIM-C normalization
```

그러나 topology가 고정이면 nonlocal address/query가 선행된 fixed routing이고, topology가 history와 함께
자라면 probabilistic-circuit ledger다. token+compiler는 같은 vtree와 SDD를 그대로 실행한다. Cycle47/56의
확률 DAG·고정부호 회로모사로 환원된다.

## 후보 B — temporal Tsetlin clause bank

raw GLIM literal과 지연 literal의 conjunction을 Tsetlin automata가 include/exclude하고 next-loss feedback으로
고친다.

```text
State: bounded clause automata
Write: feedback에 따른 literal inclusion state 수정
Compose: 전체 clause transition function을 보존할 때만 exact
Read: fired clause vote
Credit: branch error feedback
LegalOutput: GLIM-C branch vote normalization
```

bounded clause·lag에서는 finite Boolean quotient이고 arbitrary content binding/query가 없다. exact Compose를
위해 전이함수를 저장하면 DFA이고, relation/lag와 함께 clause를 늘리면 rule ledger다. Cycle27/55/111과
같은 상태 불변량이다.

## 후보 C — predictive-congruence term rewriter

GLIM execution term을 미래분포가 같은 normal form으로 rewrite하고 현재 term residual로 class를 읽는다.

```text
State: learned congruence normal form
Write: next-loss로 class split/merge 또는 rewrite 추가
Compose: NF(A++B)=NF(NF(A)++NF(B))
Read: residual/congruence class의 next distribution
Credit: prequential MDL
LegalOutput: GLIM-C
```

normal form 수가 유한하면 CSSR/WFA predictive quotient다. occurrence identity를 변수로 남기면 register·nominal
ledger이고, 임의 rewrite를 탐색하면 anti-unification/program search다. Cycle15/46/89/114로 환원된다.

## 성공원리·근본·형식·공학 종합

```text
보존된 양성:
  세 후보 모두 raw literal input과 legal output은 유지할 수 있다.

깨진 필요조건:
  주소-내용의 자생 binding과 inverse query, 자연 canonical-law ownership.

generic 부분:
  decision DAG, Boolean clause, predictive quotient/rewrite.

GLIM 고유분:
  현재는 fixed compiler와 local structural prior뿐이다.

공학:
  fixed면 capacity ceiling, growing이면 circuit/rule/state ledger, GPU는 irregular branch 비용.
```

## 다음에 필요한 비동형 증거

새 이름이나 새 상태 재료가 아니라 다음 자연증거가 먼저 필요하다.

```text
canonical proper-part law 하나가
  - 전체 legal choice의 >= 5%인 nonlocal 사건에서,
  - 같은 restricted learner/search/parameter 예산의 SHUFFLE/TOKEN보다,
  - 증분 >= 0.03 BPC와 더 작은 total MDL을 내고,
  - literal ablation이 그 이득을 직접 제거한다.
```

이 증거가 생기면 그 law를 실행하는 최소 상태대수를 다시 만든다. 현재는 law 없이 state부터 고르는 순서가
거꾸로다.

## 실행 판정

```text
READY_FOR_APPROVAL = NO
CODE = NOT_WRITTEN
CPU_RUN = NOT_RUN
GPU_RUN = NOT_RUN
NO_NEW_HYPOTHESIS = CURRENT_EVIDENCE_ONLY
ACTIVE_SEARCH = CONTINUES_WITH_NATURAL_CANONICAL_LAW_EVIDENCE
```
