# GLIM4-P continuous search — Cycle 325

작성일: 2026-08-31  
판정: `NO_NEW_HYPOTHESIS__INDEX_TRADEOFF_CONFIRMED__NO_NEW_GLIM_BIDIRECTIONAL_LAW`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
```

## 질문

Cycle226이 남긴 유일한 탈출축은 pair별 relation을 저장하지 않고 source와 query 양쪽에서
같은 route를 재계산하는 작은 공유법칙 `P`다. 최신 learned-index 하한과 한국어 언어학
증거가 이 `P`를 새로 구성하게 하는지 확인한다.

## 이미 확정된 자원 경계

임의의 `N`개 독립 value bit를 모든 주소 query로 exact하게 읽으려면 상태는 `2^N`개 value
배치를 구별해야 하므로 최소 `N` bit가 필요하다. 저장량을 줄이려면 독립성이 아니라 실제
공유법칙을 이용해야 한다.

```text
total information
  = shared law description
  + exceptions/residual values
  + route/index metadata
```

hash, adaptive probe, learned index는 세 항의 위치와 query 시간을 바꿀 뿐 relation content를
없애지 않는다. 이것은 Cycle166과 Cycle226의 기존 결론이다.

## 새 자료구조 근거

Croquevielle, Sokolovskii, Heinis (2026)는 learned index의 query-time 하한을 space overhead와
근사 model class로 표현하는 틀을 제시했다. 특히 piecewise constant/linear predictor에서도
분포와 model class에 따른 space-time tradeoff가 남는다.

- https://arxiv.org/abs/2601.06629

이 논문은 모든 possible GLIM selector의 일반 하한은 아니다. 그러나 `작은 learned router가
ledger 정보 없이 exact route를 만든다`는 탈출구를 지지하지 않는다. 좋은 learned index는
정렬 key 분포의 규칙성을 이용해 위치를 근사하고 residual search로 오차를 고친다.

## 최신 한국어 자연증거

SCRIPT는 한글 자모 구조가 morphophonological variation을 잘 나타내며 pretrained model의
표현을 보조한다고 보고했다. 하지만 방식은 subcharacter 정보를 embedding에 주입하는 것이고,
GLIM bit 자체가 nonlocal address/query law를 만든 증거는 아니다.

- https://aclanthology.org/2026.findings-acl.104/

Cho와 Kwon의 한국어 주체 높임 연구에서는 언어모델이 표면 형태통사 불일치는 잡았지만 실제
사회적 지위에 맞는 화용 제약은 안정적으로 습득하지 못했다. 이는 raw syllable/jamo form이
국소 marker 법칙은 제공해도 비국소 semantic referent law를 자동 제공하지 않는다는 방향과 맞는다.

- https://aclanthology.org/2026.scil-main.35/

이 결과도 GLIM 불가능성 증명은 아니다. 다만 아직 없는 `P`를 높임 marker나 자모 형태에서
이미 얻었다고 주장하는 것을 막는 자연 반례다.

## 성공 원리와 대조

```text
보존할 양성:
  exact evidence preservation
  address/value separation
  current-query selective read
  legal joint output

새로 필요한 것:
  raw GLIM proper-part만으로 source와 later query가 같은 relation route를 재계산하는 법칙 P

이번 근거가 실제로 준 것:
  learned index의 space/query tradeoff 확인
  subcharacter의 morphophonological 보조 신호 확인
  surface marker와 genuine semantic/pragmatic relation의 분리 확인

이번 근거가 주지 않은 것:
  P의 state birth, bidirectional route, segment Compose, predictive Credit
```

## 환원 판정

| 시도 | 환원되는 기존 계열 | 실패 원인 |
|---|---|---|
| GLIM learned index | Cycle166/226 | route metadata만 줄고 value/relation은 residual에 남음 |
| 자모·GLIM morphophonology router | F1/F2, Cycle74/151/160 | 국소 form law이며 semantic address가 아님 |
| 높임 marker 장거리 memory | Cycle104/119/227/315 | supplied surface schema, 낮은 범용 질량, TOKEN 모사 가능 |
| embedding-enhanced SCRIPT 이식 | generic vector body | 사용자 잠금과 GLIM 소유권 실패 |

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM은 legal choice와 부분조립을 제공한다. 새 semantic route law는 발견되지 않았다.

형식:
  exact value query의 정보는 law 또는 residual state에 남아야 한다. index가 이를 삭제하지 못한다.

공학:
  learned index는 regular key에서 lookup metadata/probe를 줄일 수 있으나 predictive content와
  GLIM ownership을 만들지 않는다.

generic 부분:
  distributional router, embedding, pretrained hidden, residual search.

GLIM 고유분:
  morphophonological partial form과 legal output. nonlocal semantic relation 소유권은 미확인.
```

## 최종 판정

```text
판정:
  NO_NEW_HYPOTHESIS

이유:
  새 learned-index 하한은 Cycle166/226의 자원 경계를 강화했을 뿐 탈출구를 만들지 않았다.
  최신 한국어 증거도 GLIM/subcharacter의 양성을 local morphophonology로 제한하며,
  source-query 양방향 semantic law P를 제공하지 않는다.

실행 금지:
  새 index, hash, honorific marker ledger, SCRIPT식 embedding 주입 실험.

다음에 필요한 비동형 증거:
  raw GLIM proper-part만으로 later query route를 재계산하며, matched TOKEN/SHUFFLE보다
  residual relation entropy를 최소 0.03 BPC 낮추고 segment Compose가 닫히는 자연 법칙.
```

