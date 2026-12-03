# GLIM4-P 연속 이론탐색 60차 — Thought Gestalt 성공원인 환원

작성일: 2026-08-29  
상태: `SMALL_SCALE_TRANSFORMER_GAIN_CONFIRMED__VECTOR_WORKING_MEMORY_OWNS_IT`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_60
```

## 조사 이유

`Modeling Language as a Sequence of Thoughts`는 작은 규모에서 matched GPT-2보다 실제
품질·표본효율이 좋다고 보고한 최신 사례다. 우리가 원하는 1M/10M/50M 축의 성공원인을
알고리즘 이름이 아니라 상태·쓰기·읽기로 환원한다.

## 여섯 메커니즘

- `State`: token hidden과 sentence-level dense thought vectors의 working memory.
- `Write`: 문장마다 Transformer가 만든 vector를 memory row로 append.
- `Compose`: shared Transformer block이 token과 sentence representation을 만든다.
- `Read`: 이후 문장이 과거 sentence vectors에 cross-attention.
- `Credit`: future next-token loss가 보존된 graph를 통해 과거 sentence writer까지 전달.
- `LegalOutput`: standard token vocabulary projection.

## 실제 성공원인

논문은 matched GPT-2가 같은 test loss에 도달하려면 약 `5~8%` 더 많은 data 또는
`33~42%` 더 많은 parameter가 필요하다는 scaling fit과 reversal-direction 오류 감소를
보고했다. 핵심은 다음 두 가지다.

```text
token보다 오래 사는 event-like sentence summary
future loss가 그 summary를 쓴 과거 시점까지 직접 credit
```

## GLIM 환원 판정

이는 GLIM-C/GLIM bit 구조의 양성이 아니다. sentence boundary, dense vector row,
cross-attention이 address/write/read를 제공한다. GLIM으로 그대로 옮기면

```text
sentence compiler + vector memory ledger + attention
```

이며 사용자가 거부한 `벡터화 뒤 GLIM 소실` 계열이다. row를 한 fixed state로 fold하면
58차 정보하한 때문에 관계선택력이 줄고, Boolean summary로 바꾸면 55/59차 recurrence다.

## 보존할 원리

새 GLIM 후보가 생기려면 **미래 손실이 과거의 구조적 write 선택까지 직접 책임지는 경로**를
가져야 한다. 하지만 그 write 대상은 sentence vector row가 아니라 GLIM literal lineage가
남는 object여야 한다.

## 판정

`NO_NEW_HYPOTHESIS` — TG 구현의 코드·GPU만 닫는다. 작은 Transformer를 이긴 성공원인
`persistent event summary + future credit to writer`는 다음 비벡터 write 탐색의 필수조건으로
보존한다.

## 문헌

- https://arxiv.org/abs/2512.25026

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE13_NEXT_SEQUENCE_CREDIT_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE50_NATURAL_POSITIVE_INTERSECTION_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE58_LEFT_INVERSE_BINDING_INFORMATION_BOUND_2026-08-29.md`

