# GLIM4-P continuous search — Cycle 322

작성일: 2026-08-30  
상태: `NEW_DELAYED_BOOLEAN_VALUE_CREDIT_POSITIVE__SUPPLIED_MDP_ACTION_GROUNDING_AND_DYNAMIC_BINDING_REMAIN__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU_OR_GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문

Cycle321의 Tsetlin clause를 고정 next-choice 분류기가 아니라 Cycle317의
`NEW/BIND/ASSERT/RETRACT/QUERY` action controller로 사용하고, Event Calculus/TMS 상태에서
발생한 먼 future legal-choice loss를 local delayed reward로 돌리면 raw GLIM bit에서
동적 address-value route가 태어나는가.

## 문헌에서 확인된 실제 양성

Rahimi Gorji와 Granmo의 Tsetlin RL은 Regression Tsetlin Machine을 value-function
approximator로 쓰고 value iteration, SARSA, multi-step temporal-difference target으로
미래 보상을 Boolean clause에 전파했다.

- https://doi.org/10.1007/s10489-022-04297-3

따라서 다음 좁은 양성은 맞다.

> 고정된 binary state features, action set, transition/reward 경험이 주어지면 Tsetlin
> clause는 bootstrap 또는 multi-step TD target을 통해 지연된 value credit을 받을 수 있다.

이는 Cycle321에서 비어 있던 `immediate feedback만 가능하다`를 수정한다. Tsetlin 형식도
지연 credit을 받을 수 있다.

## route birth에 적용할 때의 경계

### 1. 논문은 state·action·environment를 먼저 받는다

gridworld의 위치, 가능한 action, 다음 state와 reward가 정의돼 있다. 학습기는 raw 관측에서
`entity`, `relation`, `NEW`, `BIND`, action argument를 발명하지 않는다. value credit은
주어진 MDP의 선택을 평가하지 MDP 변수를 만들지 않는다.

### 2. exact counterfactual은 잘못된 grounding을 판별하지 못한다

Event/TMS에서 action별 다음 상태를 실행하고 future next-choice loss를 비교하려면 먼저
action과 argument가 열거돼야 한다. 잘못된 semantic naming 두 개가 같은 next-loss를 만들면
loss만으로 어느 grounding이 맞는지 고를 수 없다. 이는 Cycle84/102의 certificate search와
passive grounding 비식별성을 그대로 남긴다.

### 3. fresh address는 fixed clause vocabulary 밖이다

Tsetlin automata는 고정 literal 집합의 include/exclude를 학습한다. 문서마다 새 occurrence
address를 만들려면 time/span/register literal, allocator 또는 row ID가 추가돼야 한다.
고정 window는 장거리 binding을 잃고, time/span을 계속 열면 growing ledger가 된다.

### 4. TD는 Credit만 수리한다

```text
delta_t = r_t + gamma V(S_(t+1)) - V(S_t)
```

이 식은 이미 선택된 action path에 credit을 준다. 어떤 과거 span을 주소로 삼고 어느 value를
쓸지, later query가 같은 주소를 어떻게 재생성할지는 정의하지 않는다. state가 binding을
버리면 multi-step TD도 복구하지 못한다.

### 5. model-based rollout 비용

각 시점의 모든 `action x argument`를 future horizon까지 실행하면 후보 수와 horizon에 비례해
rollout이 늘어난다. argument가 raw spans면 조합폭발하고, beam/pruning을 넣으면 RAPI program
search가 된다. replay/trajectory buffer는 별도 growing ledger다.

### 6. GLIM 소유권

action controller와 TD target은 decoded TOKEN이나 matched SHUFFLE bit에도 동일하게 적용된다.
GLIM-C는 합법 branch와 exact execution clock을 제공하지만 semantic action grounding은
제공하지 않는다. 따라서 Tsetlin RL 양성을 GLIM 고유 route birth로 귀속할 근거가 없다.

## 여섯 메커니즘

```text
State:
  global Tsetlin clause automata + supplied Event/TMS discourse state.

Write(address,value):
  supplied grounded action이면 Event/TMS에 쓸 수 있음.
  raw GLIM에서 address와 argument를 만드는 Write는 없음.

Compose(S_A,S_B):
  fixed controller는 순차 실행 가능.
  독립 segment state는 incoming referents/actions 없이 exact-compose되지 않음.

Read(query,state):
  supplied QUERY action이면 TMS가 읽음.
  query address의 자생과 여러 past row 중 선택은 없음.

Credit:
  multi-step TD/SARSA로 delayed value credit 가능. 이번 후보의 실제 양성.
  grounding·allocator·argument 선택 credit은 combinatorial search 또는 supplied label 필요.

LegalOutput:
  GLIM-C legal branch normalization으로 조건부 통과.
```

## 성공·실패 원인 대입

```text
성공 원리와 맞는 부분:
  사용된 고정 action path까지 delayed credit을 보낼 수 있음.

결정적 미충족:
  route birth 전의 address-value 분리 Write와 query-selected Read가 없음.

과거 실패 동형:
  Cycle84 RAPI certificate search
  Cycle102 passive grounding source reduction
  Cycle317 supplied DRT action/state
  Cycle319 fresh-name/register ledger
  Cycle28 credit-only repair
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM bit를 fixed Boolean literal로 직접 소비할 수 있으나 의미 action은 아니다.

형식:
  finite clause controller와 exact Event/TMS transition은 명시 가능하다.
  open-world fresh address와 segment-independent Compose는 닫히지 않는다.

공학:
  clause evaluation은 bitwise 구현 가능하다.
  long-horizon action-argument rollouts와 ledger 비용이 병목이며 same-device LM 증거는 없다.

generic 부분:
  Tsetlin value approximation, TD/SARSA, Event/TMS transition.

GLIM 고유분:
  legal branch executor뿐이며 dynamic semantic route 소유권은 없음.
```

## 최종 판정

`NEW_DELAYED_BOOLEAN_VALUE_CREDIT_POSITIVE__TSETLIN_RL_PROVES_THAT_FIXED_BINARY_STATE_ACTION_PROBLEMS_CAN_PROPAGATE_BOOTSTRAPPED_OR_MULTI_STEP_TD_VALUE_TARGETS_INTO_LOGICAL_CLAUSES__THIS_CLOSES_THE_NARROW_DELAYED_FEEDBACK_GAP_OF_CYCLE321__THE_METHOD_STARTS_WITH_AN_ENUMERATED_MDP_STATE_ACTION_SET_TRANSITION_EXPERIENCE_AND_REWARD_AND_DOES_NOT_BIRTH_ENTITY_RELATION_ACTION_ARGUMENT_OR_QUERY_IDENTITIES_FROM_RAW_GLIM_BITS__EVENT_TMS_COUNTERFACTUALS_CAN_SCORE_ONLY_ALREADY_GROUNDED_ACTIONS__FIXED_LITERAL_CLAUSES_CANNOT_ALLOCATE_UNBOUNDED_FRESH_OCCURRENCE_ADDRESSES_WITHOUT_TIME_SPAN_REGISTER_LITERALS_OR_A_GROWING_LEDGER__TD_REPAIRS_CREDIT_AFTER_ACTION_SELECTION_BUT_DOES_NOT_DEFINE_ADDRESS_VALUE_WRITE_QUERY_SELECTIVE_READ_OR_ASSOCIATIVE_SEGMENT_COMPOSE__FULL_ACTION_ARGUMENT_ROLLOUT_RETURNS_TO_RAPI_PROGRAM_SEARCH_AND_REPLAY_STORAGE__TOKEN_AND_SHUFFLE_CAN_RUN_THE_SAME_CONTROLLER__COMPONENT_POSITIVE_ONLY__NO_ROUTE_BIRTH__NO_READY_CANDIDATE`

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 조건

Tsetlin 계열의 노브는 여기서 닫는다. 다음 후보가 열리려면 다음 중 하나가 필요하다.

1. passive raw prefix에서 target 전에 관측되는 high-mass two-sided route witness,
2. fresh occurrence address를 별도 row ID 없이 만들고 later query가 같은 key를 재생성하는 법칙,
3. supplied semantic action 없이 predictive loss만으로 action argument를 식별하는 유일성 정리.

이 셋 없이 eligibility, TD horizon, clause 수, register 수를 바꾸는 것은 실패 반복이다.

