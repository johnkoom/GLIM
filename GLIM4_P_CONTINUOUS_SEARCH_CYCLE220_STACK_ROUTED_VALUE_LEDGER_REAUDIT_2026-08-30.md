# GLIM4-P 연속탐색 Cycle 220 — stack-routed value ledger 재감사

날짜: 2026-08-30  
판정: `PARTIAL_GATHER_ONLY__STACK_SELECTS_TOP_FRAME_BUT_DOES_NOT_LEARN_VALUE_TRANSFORM`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 새 역할분리로 다시 묻기

Cycle215 이후 역할은 `learner=Route/Law`, `ledger=Value/Exception`이다. 이 관점에서는 stack이
모든 의미를 계산할 필요가 없다. natural nested relation에서 top frame만 정확히 고르면 Gather 역할은
할 수 있다.

```text
learner: observable push/pop law -> top frame route
ledger:  frame content/value와 posterior
```

## 통과하는 부분

- 실제 delimiter·연결어미가 control을 주는 제한된 nested subset에서는 거리와 무관하게 top frame을 고른다.
- stack depth만큼 occurrence identity를 충돌 없이 보존할 수 있다.
- fixed pushdown law의 segment summary와 boundary stack effect를 정의할 수 있다.
- 전수 ledger scan 없이 top frame 하나를 Gather한다.

따라서 stack은 route가 항상 무용한 것이 아니라 **nested relation의 부분 Gather**라는 판정이 정확하다.

## 남는 실패

top frame에 raw content `V`를 보존해도 current legal branch를 만드는 법은 별도다.

```text
exact (V,query)->next count -> sparse clause/context ledger
surface edit similarity     -> alignment/subsequence selector
learned compact transform   -> latent/vector 또는 program induction
relation type Z only        -> 서로 다른 V가 충돌
```

GAST 자연판은 GLIM phase/jong을 push/pop으로 오인해 mass `0.027%`, gain `-0.000016 BPC`였고,
Cycle120의 실제 connective stack도 이 value transform 빈칸에서 닫혔다. push/pop·depth·guard를 바꾸는 것은
이 실패를 고치지 않는다.

## 여섯 메커니즘

```text
State:       stack control + raw frame value ledger
Write:       observable opener에서 V push
Compose:     fixed pushdown transfer와 boundary effect
Read:        closer/query가 top frame을 고름; V->next transform은 미정
Credit:      route correctness와 legal next-bit NLL을 분리 가능
LegalOutput: GLIM-C로 완성
```

Read의 첫 절반만 닫혔다. 따라서 general predictor 후보가 아니다.

## 근본·형식·공학 판정

```text
근본:
  glyph bit 자체를 control로 쓰지 않고 raw에서 검증된 marker만 쓴다.

형식:
  nested occurrence selection은 정확하지만 crossing/coreference/topic relation은 못 고른다.

공학:
  stack route는 O(depth) state와 O(1) top Read가 가능하다.
  content law가 없으면 exact ledger sparsity와 total bits가 남는다.

GLIM 고유분:
  allomorph/합법 경계의 control 비용 절감뿐이며 nonlocal value ownership은 없음.
```

## 판정

```text
맞음:
  자연 control이 주어진 nested subset에서 stack은 장부의 top row를 날카롭게 고르는 Gather가 된다.

틀림:
  row 선택과 그 row의 content를 다음 출력으로 변환하는 것은 같은 문제다.
  기존 GAST/connector stack을 learner-ledger 이름으로 바꾸면 새 후보가 된다.

미확인:
  raw GLIM에서 stack frame content를 matched controls보다 짧은 shared value law로 바꾸는 방법.
```

stack 코드·튜닝은 봉인 상태를 유지한다. 이후 후보는 route 선택뿐 아니라 `selected V -> legal next`
조건부 엔트로피를 controls보다 줄이는 비동형 law가 있어야 한다.

## 내부 근거

- `GLIM4_02_GAST_NATURAL_SCOPE_POST_AUDIT_2026-08-27.md`
- `GLIM4_02_PREDICTIVE_PROGRAM_ECOLOGY_PRE_EXPERIMENT_REDUCTION_2026-08-27.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE120_CONNECTIVE_RELATION_MEMORY_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE215_LEARNER_LEDGER_NONREDUNDANCY_GATE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE218_CORRELATIVE_PAIR_VALUE_CARRIER_AUDIT_2026-08-30.md`
