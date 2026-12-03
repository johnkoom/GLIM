# GLIM4-P 연속탐색 Cycle 94 — tier state의 occurrence-identity 삼분법

작성일: 2026-08-29  
대상: `Cycle93 TSL state`  
상태: `TYPE_TIER_CANNOT_GAIN_UNBOUNDED_IDENTITY_WITHOUT_REGISTER_OR_LEDGER`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 반복감사

Cycle93의 type-only tier에 origin/copyless streaming string transducer를 붙여 occurrence
provenance를 보존하는 길을 검토했다. 그러나 string/register transducer는 Cycle35에서 이미
감사됐다. 새 코드나 문헌후보로 다시 세지 않는다.

## 삼분법

동시에 살아 있는 관련 occurrence가 `m`개이고 각각의 identity/value가 `V`가지일 수 있으며,
미래 query가 그중 하나를 선택한다고 하자. 정확한 선택읽기를 위해 상태는 서로 다른 assignment를
구별해야 한다.

### 1. type-only tier

```text
State = 최근 k-1개의 feature class
memory = O(k log |T|)
```

거리와 무관하고 작지만 같은 class의 두 occurrence를 합친다. vowel/consonant agreement 같은
feature law는 읽어도 `어느 명사/사건인가`는 읽지 못한다.

### 2. bounded origin register

```text
State = tier + K identity registers
memory = O(K log |V|)
```

최대 K개 identity는 보존하지만 `m>K`에서 충돌·퇴거가 필연적이다. equality/freshness는 token
재부호화에도 동일하므로 canonical GLIM 고유분이 아니다. 이는 Cycle35의 register/nominal
binding과 같다.

### 3. unbounded origin tape

모든 `m` occurrence를 exact하게 보존하면 가능한 value assignment가 `|V|^m`개이므로

```text
bits(State) >= m log2 |V|
```

이다. address/order까지 임의면 추가 식별정보가 필요하다. copyless update는 같은 origin의
중복복사를 막을 뿐 서로 다른 origin 정보량을 없애지 않는다. 이는 growing string register,
tape, graph, ledger이며 Cycle10/58/92 하한으로 돌아간다.

## TSL과 RAPI에 주는 결론

Cycle93의 tier projector는 `어떤 feature type이 관련 있는가`를 거리독립적으로 해결한다.
하지만 `어느 occurrence의 값인가`는 해결하지 않는다.

```text
pi/G law owns:
  membership of feature types
  allowed/weighted feature transition
  inverse query for the same feature class

pi/G law does not own:
  arbitrary occurrence address
  multiple same-type identities
  content-selective relation query
```

따라서 TSL을 general relation state로 확장하려면 register/tape가 아닌 네 번째 identity 압축원리가
필요하지만, exact arbitrary assignment에서는 정보하한상 그런 원리는 없다. 남은 가능성은 자연
분포가 arbitrary가 아니어서 identity가 작은 **lossy predictive equivalence class**로 충분한
경우뿐이다.

## 여섯 메커니즘 판정

```text
State:       type-only tier는 작음 / identity tier는 register·ledger 성장
Write:       feature class update는 가능 / arbitrary address-value write는 하한 적용
Compose:     tier suffix 합성은 가능 / same-type occurrence identity 합성은 불가
Read:        feature constraint는 가능 / content-selective identity query는 불가
Credit:      next-loss/MDL 가능
LegalOutput: GLIM-C 가능
```

형식표의 네 칸이 type-level에서는 완성되지만 GOAL의 occurrence-level 의미와 다르다.

## 판정

```text
맞음:
  TSL은 작은 상태로 장거리 feature type을 보존하는 새 유효 원리다.

틀림:
  origin/copyless register를 붙이면 장부 성장 없이 arbitrary identity도 보존된다.

미확인:
  자연 next prediction에는 identity 대신 작은 lossy tier-equivalence만으로 충분한 큰 질량이 있다.
```

최종 상태는
`BLOCKED_FOR_EXACT_IDENTITY__OPEN_ONLY_FOR_NATURAL_LOSSY_SUFFICIENT_STATE`.

코드·학습·GPU는 열지 않는다. predictive rate-distortion/lossy sufficient state는 이미
Cycle16에서 right-congruence를 강제하면 predictive quotient, soft posterior면 RNN/PSR,
예외를 두면 ledger로 환원됐다. 따라서 그 방향도 다시 열지 않는다. 다음 탐색은 Cycle93의
새 tier-skip 불변량 자체에 한정해, raw Korean morphotactics에서 외부 형태주석 없이 큰 자연질량을
갖는 direct GLIM projector가 문헌상 존재하는지만 본다.

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE10_CONDITIONAL_NO_GO_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE35_REGISTER_OPERATOR_PARSE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE58_LEFT_INVERSE_BINDING_INFORMATION_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE92_EXACT_MEMBERSHIP_SET_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE93_TIER_SKIP_SUBREGULAR_STATE_AUDIT_2026-08-29.md`
