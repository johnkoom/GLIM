# GLIM4-P 연속탐색 Cycle 230 — boundary-context × choice-node 장부 반복차단

날짜: 2026-08-30  
판정: `BLOCKED_REPEAT__CHOICE_CONDITIONED_LONG_LEDGER_IS_GRAMMAR_SUFFIX_PRODUCT_OR_TOKEN_CONTEXT_TRIE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 후보

긴 문맥 state는 문자경계에서 한 번만 고정하고, GLIM legal trie의 forced edge는 건너뛰며 choice node마다
다음 branch count를 읽는다.

```text
key   = (boundary context h, legal choice node q)
value = count(bit 0), count(bit 1)
```

CEPS처럼 recurrent state를 글자당 여러 번 갱신하지 않으므로 장거리 state와 output clock을 분리한다.

## 환원

`h`를 짧게 두면 `(grammar state, context suffix)` CTW/PPM인 GACTM과 grammar×suffix product다.
GACTM 1M은 TRUE가 SHUFFLE보다 `+0.183819 BPC` 좋았지만 token bigram보다 `0.681623 BPC` 나빴다.

`h`를 충분히 길고 exact하게 두면 각 boundary context 아래 next character의 branch-count trie를 저장하는
token/character context trie다. trie factorization은 11,185-way row를 branch rows로 재표현할 뿐, next-token
분포 정보를 없애지 않는다. TOKEN도 같은 code lengths와 같은 tree ledger를 가질 수 있다.

```text
short h -> GACTM/CTW predictive quotient
long exact h -> token context trie / exact n-gram ledger
learned h -> predictive state/vector/class model
```

따라서 새 상태대수는 없다.

## CEPS와 다른 점, 그래도 열 수 없는 이유

CEPS의 직접 실패원인인 choice마다 GRU state update는 피한다. 그러나 CEPS 사후감사가 이미 제안한
`slow state + stateless program decoder`가 성립하려면 lexical output distribution이 canonical program에서
압축돼야 한다. program-logit oracle과 GACTM은 grammar sharing이 lexical probability sharing을 충분히
주지 못한다고 닫았다.

exact lexical residual을 다시 붙이면 `(h,q)` ledger가 자라며, 이를 SDTL/RPPER로 압축하는 것은 현재
`efficient ledger` 공학이지 GLIM-P relation law가 아니다.

## 여섯 메커니즘

```text
State:       boundary suffix/context index + choice-node count rows
Write:       다음 character path의 choice edge마다 (h,q,bit) count 증가
Compose:     context rows 합산 + boundary event replay
Read:        h를 고정하고 legal trie choice마다 posterior 조회
Credit:      exact character NLL
LegalOutput: forced edge=1, choice posterior product
```

형식은 완성되지만 State가 기존 grammar×suffix/count ledger다.

## 판정

```text
맞음:
  state clock과 output clock을 분리해 CEPS의 직렬 recurrent 병목은 피할 수 있다.

틀림:
  boundary context×choice count가 새 GLIM 학습원리다.
  trie factorization만으로 lexical next distribution 정보량이 사라진다.

미확인:
  canonical GLIM proper-part가 exact lexical residual bytes를 matched TOKEN보다 크게 줄이는 새 불변량.
```

context 길이, choice state, CTW depth, residual 폭을 바꾼 코드는 열지 않는다. 이 안은 GLIM-P가 아니라
필요하면 A 장부의 다른 layout으로만 다뤄야 한다.

## 내부 근거

- `GLIM_GACTM_CTW_판정.md`
- `GLIM_GRAMMAR_SUFFIX_PRODUCT_무실행판정_2026-08-24.md`
- `GLIM4_01_CEPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_01_PROGRAM_LOGIT_ORACLE_POST_AUDIT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE185_BOUNDARY_LAW_LEDGER_DUPLICATION_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE229_FORCED_BRANCH_LEDGER_ELIMINATION_BLOCK_2026-08-30.md`
