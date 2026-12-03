# GLIM4-P 연속탐색 Cycle 229 — grammar-forced branch 장부삭제 반복차단

날짜: 2026-08-30  
판정: `BLOCKED_REPEAT__FORCED_BRANCH_POSTERIOR_IS_LOAD_BEARING_UNDER_GLOBAL_LEGAL_PROJECTION`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 겉보기 후보

GLIM legal trie에서 자식이 하나인 forced edge는 합법 선택이 없으므로, 그 위치의 LCC/SDTL posterior
row를 삭제하고 bit를 확률 1로 통과시킬 수 있어 보인다. 이는 GLIM grammar를 직접 쓰므로 generic
SDTL/RPPER보다 canonical ownership 가능성도 있어 보인다.

## 현재 LCC/GLIM-C의 실제 확률

현재 projected character probability는 각 legal codeword path의 raw bit 확률을 먼저 곱한 뒤 모든 legal
terminal에 대해 한 번 정규화한다.

```text
P_G(c | h) = P_bit(code(c) | h)
           / sum_z_in_Legal P_bit(code(z) | h)
```

어떤 unary edge의 raw factor가 그 subtree의 모든 leaf에는 공통이어도, 앞선 sibling subtree의 leaf에는
공통이 아니다. 따라서 그 factor는 해당 subtree와 sibling 사이의 질량을 바꾸며 분자·전체분모에서
상쇄되지 않는다.

오직 모든 legal codeword가 공유하는 root 공통 prefix의 factor만 전 terminal에 공통이라 상쇄된다.
하지만 live 64-bit row는 grammar phase와 분리되지 않은 literal history count이므로, 같은 row가 다른
load-bearing 위치에서도 조회될 수 있다. open-world exact predictor에서 phase별 query 용도를 증명하지
않고 row 전체를 삭제할 수 없다.

## CEPS가 이미 검사한 변경

CEPS는 forced transition을 실제 확률 1로 건너뛰고 choice event만 recurrent state에 넣었다. 이것은
현재 global projection과 같은 prediction function을 exact 압축한 것이 아니라 **출력 factorization을
바꾼 모델**이었다.

```text
CEPS TRUE                    4.517979 BPC
flat character              4.346697 BPC
GLIM4-01 order64             4.096600 BPC
TRUE - order64              +0.421379 BPC 악화
SHUFFLE - TRUE canonical     +0.061624 BPC 양성
```

canonical grammar 신호는 있었지만 lexical probability를 보존하지 못했다. forced edge를 1로 만드는
모델을 폭·상태·학습률만 바꿔 다시 실행하면 CEPS/GACTM 반복이다.

## FPE/TCL과 다른 이유

```text
FPE:
  삭제 row posterior == 실제 fallback posterior
  모든 query 출력이 exact 동일

TCL:
  topology side information으로 같은 count pair를 exact 복원
  모든 query 출력이 exact 동일

forced-row deletion:
  raw posterior를 1로 바꿔 subtree mass를 변경
  현재 global projected character distribution이 달라짐
```

따라서 성공한 exact 장부 원리를 적용할 수 없다.

## 여섯 메커니즘

```text
State:       grammar phase + choice-only posterior state
Write:       forced event는 생략하고 choice event만 기록
Compose:     choice event stream/count 합성
Read:        forced edge=1, choice edge posterior
Credit:      바뀐 legal character NLL
LegalOutput: local forced execution + choice normalization
```

형식은 CEPS program layer와 동일하며 현재 LCC 확률을 exact 보존하는 storage compiler가 아니다.

## 판정

```text
맞음:
  forced edge를 생략하는 별도 GLIM output model은 정의 가능하다.
  canonical assignment 신호는 실제로 있었다.

틀림:
  현재 SDTL/RPPER에서 forced-position posterior row를 지워도 character probability가 그대로다.
  이를 새 exact 장부축으로 다시 실행할 수 있다.

미확인:
  global projection의 lexical 질량을 exact 보존하면서 grammar 공통인수만 row 단위로 제거하는 큰 자연집합.
```

새 phase key, choice-state 수, recurrent 폭을 바꾸는 코드는 열지 않는다. 장부의 남은 exact 최적화는
FPE/SDTL/RPPER/TCL 같은 출력동치 증명이 먼저 되는 경우만 허용한다.

## 내부 근거

- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_01_CEPS_ONE_EXPERIMENT_CONTRACT_2026-08-26.md`
- `GLIM4_01_CEPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_LCC_ONE_EXPERIMENT_LOCAL.py`
- `GLIM4_A_TCL_100M_TRAIN_ONLY_VERDICT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE205_FALLBACK_POSTERIOR_ELIMINATION_THEORY_PASS_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE228_RELATION_TYPE_AGGREGATE_REPEAT_BLOCK_2026-08-30.md`
