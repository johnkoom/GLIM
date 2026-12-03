# GLIM4-P 연속 이론탐색 13차 — next-sequence credit 환원

작성일: 2026-08-29  
상태: `CREDIT_SIGNAL_USEFUL__STATE_INVARIANT_NOT_CREATED__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_13
```

## 문헌에서 확인한 실제 새 점

REFINE은 fast-weight 모델에 한 token CE만 주는 대신 entropy가 높은 위치에서 여러 token을
rollout하고, self-supervised sequence reward와 GRPO로 학습했다. LaCT-760M과 DeltaNet-1.3B의
long-context retrieval/QA에서 NTP supervised fine-tuning보다 개선됐다.

근거: https://arxiv.org/abs/2602.16704

이 결과는 `먼 관계에는 한 점의 다음 loss보다 다음 구간의 일관성 credit가 유용할 수 있다`는
양성 근거다. 그러나 상태는 여전히 dense fast-weight matrix이고 GLIM 실험이 아니다.

## 종이 후보 — GLIM future-program residual

현재 prefix 뒤 가능한 길이 `H`의 합법 GLIM continuation program들을 weighted trie로 유지하고,
관측 bit가 오면 그 bit의 Brzozowski derivative로 상태를 갱신하는 방식을 검토했다.

```text
State:
  F_t = weighted set/trie of legal future GLIM programs.

Write(bit b):
  F_(t+1) = Derivative_b(F_t), then append newly proposed futures.

Compose(A,B):
  weighted-language concatenation and derivative composition.

Read:
  root 0/1 branch masses normalized over Legal(g_t).

Credit:
  length-H continuation log score or sequence-level proper reward.

LegalOutput:
  GLIM-C grammar intersection.
```

## 환원

1. future set을 고정 크기로 유지하면 weighted NFA/PSR/predictive automaton의 belief state다.
2. 정확 continuation trie를 유지하면 후보 수와 문맥에 따라 자라는 ledger다.
3. 새 future를 neural generator가 제안하면 그 generator가 실제 predictor다.
4. GLIM-C intersection은 합법 출력만 보장하고 semantic continuation을 만들지 않는다.
5. sequence reward는 기존 상태에 더 넓은 credit를 줄 뿐, 잃은 binding 정보를 복원하지 않는다.

따라서 `future를 저장한다`는 표현은 past-state 문제를 없애지 않고 right-congruence의 방향만
뒤집는다.

판정: `BLOCKED_REPEAT__WEIGHTED_PREDICTIVE_AUTOMATON`.

## 보존할 성공 원리

next-sequence credit 자체는 폐기하지 않는다. 이후 비동형 State/Write/Read 객체가 생기면
즉시 next-bit CE와 함께 비교할 가치가 있다. 다만 credit만 바꾼 후보는 실험하지 않는다.

