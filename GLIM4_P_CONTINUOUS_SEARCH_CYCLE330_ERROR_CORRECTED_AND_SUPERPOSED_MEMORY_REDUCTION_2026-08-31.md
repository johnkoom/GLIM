# GLIM4-P 연속 탐색 Cycle 330

- 날짜: 2026-08-31
- 범위: HCTW 1M 봉인 실패 뒤의 비실행 이론 감사
- 코드 작성: 0
- 학습 실행: 0
- GPU 실행: 0
- 후보 상한: 서로 다른 계보 최대 3개

## 1. 잠금 목표

한글 글자를 비트로 직접 치환한 GLIM의 구조가 일반 벡터 임베딩의 전처리 장식으로 소실되지 않으면서, 말뭉치의 동적 의미·문맥 관계를 학습하고 보존하며 질의에 따라 선택 읽기하는 일반 예측기관을 찾는다.

HCTW는 합법 출력 compiler/writer로만 봉인한다. HCTW 수정·재실행과 10M·50M·100M 승격은 금지한다.

## 2. 이번 감사의 판정 기준

후보는 다음을 모두 설명해야 한다.

1. `State`: 관계를 어디에 어떤 정보량으로 보존하는가.
2. `Write`: 자연 말뭉치 증거가 상태를 어떻게 바꾸는가.
3. `Compose`: 떨어진 구간·관계를 유계 비용으로 어떻게 합성하는가.
4. `Read`: 현재 질의에 필요한 관계만 어떻게 선택하는가.
5. `Credit`: 예측 오차가 어느 쓰기·관계로 돌아가는가.
6. `LegalOutput`: 한글 조립 합법성과 다음 글자 확률을 어떻게 공동 결정하는가.

추가 필수 조건은 두 가지다.

- GLIM 비트가 입력 표기만이 아니라 상태 주소·관계 값·읽기 경로 중 적어도 하나를 인과적으로 소유해야 한다.
- 기존 장부, 벡터 초상태, Tsetlin/이진 최적화, 고정폭 중첩기억의 이름 변경이어서는 안 된다.

## 3. 근본·형식·공학 참고사항

- **근본 구조:** GLIM은 단순 이진열이 아니라 한글 글자의 초성·중성·종성 조립 구조를 실행 가능한 비트로 옮긴 체계다.
- **형식 조건:** 정확한 조립과 합법 출력은 증명 가능한 compiler 불변량이다. 그러나 이것만으로 말뭉치의 임의 의미 관계가 생기지는 않는다.
- **공학 조건:** 임의 관계를 정확히 보존하려면 발생별 장부, 공유 법칙과 잔차, 또는 원문 재탐색 중 하나의 정보 비용이 필요하다. 고정폭 중첩은 그 비용을 없애지 않고 충돌로 바꾼다.
- **성공 원리:** 증거 보존, 동적 관계 학습, 주소/값 분리, 질의 선택 읽기, 다중 시간척도, 확장 가능한 관계 용량, 합법 출력의 공동 최적화가 함께 있어야 한다.

## 4. 논문 유래 후보 환원

### A. 반복 오차교정 Write — GradMem

근거: [GradMem](https://arxiv.org/abs/2603.13875)은 고정된 Transformer 앞의 연속 prefix memory token을 자기복원 손실의 반복 gradient step으로 갱신한다. 같은 메모리 크기에서 일회성 forward write보다 반복 write가 용량을 높인다는 양성 증거다.

| 계약 | 감사 |
|---|---|
| State | 연속 memory-token 벡터. GLIM 고유 상태가 아니다. |
| Write | 복원 오차를 이용한 반복 gradient write는 실재한다. |
| Compose | 별도 유계 구간 합성 법칙이 없고 Transformer 계산에 위임한다. |
| Read | attention이 memory token을 읽는다. 기능은 있으나 사용자가 제외한 벡터 경로다. |
| Credit | 미분 가능한 복원 손실로 명확하다. |
| LegalOutput | 일반 token/softmax 출력이며 한글 조립 합법성을 소유하지 않는다. |

GLIM 비트로 이산화하면 새 핵심이 생기지 않는다. gradient 대신 bit flip·clause search를 쓰는 순간 기존 Tsetlin/이산 최적화 계보가 되고, 관계 주소와 선택 읽기는 여전히 별도로 공급해야 한다. 여러 backward write step은 학습시간·전력 우위 목표에도 불리하다.

**판정: 환원 실패.** 가져올 수 있는 것은 “write를 오차로 재검토하라”는 원리뿐이며 GLIM 고유 State/Compose/Read는 없다.

### B. 결합·중첩 대수 — HRR/FHRR + Hopfield cleanup

근거: [Holographic Memory 연구](https://arxiv.org/abs/2606.24948)는 HRR/FHRR 결합·중첩과 Hopfield 정리를 지식 그래프에 시험했다. 원자 사실 회수는 가능하지만 두 단계 합성은 우연 수준이고, 연결도가 높은 사실의 회수 정확도는 전형적 원자 사실의 약 `0.26~0.48배`로 떨어진다.

| 계약 | 감사 |
|---|---|
| State | 고정폭 연속/복소 hypervector 중첩 상태다. |
| Write | bind 후 superpose한다. |
| Compose | algebraic bind/unbind는 있으나 다단계 의미 합성의 정확성이 보존되지 않는다. |
| Read | unbind와 Hopfield cleanup이 필요하다. |
| Credit | 자연 말뭉치의 온라인 예측 오차를 관계 쓰기에 배분하는 규칙이 없다. |
| LegalOutput | 한글 조립 합법 출력과 무관하다. |

비트 hypervector로 바꾸면 HDC/VSA 계보의 재명명이다. 메모리를 줄인 것이 아니라 충돌·cleanup 오차로 비용을 이동한다. 이번 실증은 그 한계가 다단계 관계와 고연결도에서 바로 나타남을 보여준다.

**판정: 반증 강화.** GLIM용 새 후보가 아니라 고정폭 중첩기억을 다시 열지 말아야 할 근거다.

### C. 주소 가능한 변수 결합 — Transformer 내부 메커니즘

근거: [Variable Binding 연구](https://arxiv.org/abs/2505.20896)는 symbolic program에서 Transformer가 residual stream을 주소 가능한 기억으로 쓰고, 전문화된 attention head가 위치 사이의 값을 routing하여 역참조를 수행함을 분석한다.

| 계약 | 감사 |
|---|---|
| State | 위치별 residual vector가 주소 가능한 상태다. |
| Write | 학습된 층이 변수와 값을 residual stream에 기록한다. |
| Compose | 여러 층과 attention routing이 역참조를 합성한다. |
| Read | query-key attention이 필요한 위치를 선택한다. |
| Credit | backpropagation이 담당한다. |
| LegalOutput | 일반 token 출력이며 GLIM compiler가 아니다. |

이 결과는 GLIM이 아직 못 만든 부품이 “질의가 붙은 주소 가능한 관계 상태와 routing”임을 확인한다. 하지만 해법 자체가 벡터+attention이므로 후보로 채택하면 GLIM 비트는 다시 전처리 표기가 된다.

**판정: 요구 부품의 양성 대조군.** GLIM 후보는 아니다.

## 5. 중복·비동형 감사

| 경로 | 새로 확인된 것 | 기존 계보로의 환원 | 생존 |
|---|---|---|---|
| GradMem | 반복 오차교정 write의 양성 효과 | vector prefix + Transformer; 이산화 시 Tsetlin/최적화 반복 | 아니오 |
| HRR/FHRR | 결합·중첩의 다단계·고연결도 간섭 | HDC/VSA/고정폭 중첩기억 반복 | 아니오 |
| Transformer binding | 주소 상태와 query routing의 실제 역할 | 사용자가 제외한 vector+attention 양성 대조군 | 아니오 |

세 경로 모두 새 `State/Write/Compose/Read/Credit/LegalOutput` 묶음을 만들지 못했다. 따라서 HCTW와 결합하거나 코드를 작성할 근거도 없다.

## 6. 단일 판정

`NO_NEW_HYPOTHESIS__PAPERS_CONFIRM_ADDRESSABLE_CAPACITY_REQUIREMENT_BUT_NO_RAW_GLIM_OWNED_NONVECTOR_STATE`

- 이번 탐색에서 살아남은 새 알고리즘 후보: `0`
- HCTW 재개: `금지`
- 1M 재실행: `금지`
- 10M·50M·100M 승격: `금지`
- Transformer 비교표 작성: `실측 checkpoint가 없어 보류`

새 가설을 다시 열 수 있는 최소 증거는 raw GLIM proper-part가 같은 경로에서 `주소 생성 + 질의 선택 + 관계 합성`을 모두 수행하는 공유 법칙 `P`다. 이 법칙이나 자연 말뭉치상의 비국소 효과가 제시되기 전에는 ledger, vector, 중첩기억, 이산 optimizer의 변형을 새 발명으로 세지 않는다.
