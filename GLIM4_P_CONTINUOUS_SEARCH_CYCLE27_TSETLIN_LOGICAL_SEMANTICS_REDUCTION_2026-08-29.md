# GLIM4-P 연속 이론탐색 27차 — Tsetlin logical semantics 환원

작성일: 2026-08-29  
상태: `CYCLE_27_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_27
```

## 후보

float embedding 대신 GLIM literal의 conjunction/disjunction clause로 문맥 의미와 다음 bit를
표현하고, Tsetlin automata의 보상/벌점으로 clause를 학습한다.

- State: bounded clause bank와 최근 literal window
- Write: automata가 clause literal include/exclude 갱신
- Compose: clause conjunction과 vote
- Read: legal branch별 signed clause vote
- Credit: next-bit 정오표에 따른 Type-I/II feedback
- LegalOutput: GLIM-C branch mask

## 문헌상 실제 경계

Tsetlin Machine Embedding은 context word의 논리식을 target word의 표현으로 만들지만, target별
연결과 corpus-wide word co-occurrence를 사용한다. dense float 대신 sparse logical embedding을
만든 것이지 GLIM literal에서 의미를 직접 도출한 것은 아니다.

2026 ACL의 semantic bootstrapping 연구는 vanilla symbolic TM이 semantic generalization을
결여한다고 명시하고, LLM이 생성한 sub-intent와 synthetic data를 넣어서 BERT급 분류성능에
접근했다. 외부 LLM prior를 빼면 현재 목표의 빈칸이 그대로 남는다.

근거:

- https://arxiv.org/abs/2301.00709
- https://aclanthology.org/2026.findings-acl.1510/

## 로컬 환원

GLIM word를 clause literal로 정확히 구별하면 단어별 minterm/row가 되어 symbolic embedding
ledger다. literal 수를 제한해 component pattern을 공유하면 reusable Boolean relation-law
계열이며 자연 canonical 고유분은 `0.002122 choice-BPC`뿐이었다. 시간 window를 늘리면
ConvTextTM/Boolean context circuit이고, long-range binding을 위한 주소는 따로 없다.

## 판정

`BLOCKED_REPEAT__CLAUSE_BANK_NEEDS_WORD_LEDGER_OR_EXTERNAL_SEMANTIC_TEACHER`

clause 수, vote threshold, automata state 수를 조정하지 않는다. 외부 LLM/embedding이 제공한
의미를 GLIM-P의 자생 의미로 계산하지 않는다.
