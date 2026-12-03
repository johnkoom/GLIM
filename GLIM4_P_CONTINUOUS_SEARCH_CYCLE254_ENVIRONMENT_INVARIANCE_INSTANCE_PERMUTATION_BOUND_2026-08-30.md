# GLIM4-P 연속탐색 Cycle 254 — 환경 불변성과 개별 관계행 순열 경계

작성일: 2026-08-30  
판정: `NEW_INSTANCE_IDENTIFIABILITY_BOUND__ENVIRONMENT_VARIATION_CAN_SELECT_INVARIANT_TYPES_BUT_CANNOT_BREAK_WITHIN_TYPE_OCCURRENCE_PERMUTATION__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU_ORACLE = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
목표:
  raw GLIM 문자-비트가 learner와 exact residual ledger의 실제 State/Write/Read에 남고,
  공유법칙은 반복 관계를 압축하며 current query는 필요한 occurrence만 선택 읽는다.

이번 비동형 질문:
  문서·화자·시점 같은 관측 환경 E의 변화가 별도 의미 label 없이 relation type Z뿐 아니라
  동일 type 안의 개별 과거 관계행 A까지 식별하는가.

반복 금지:
  Cycle42의 environment-invariant Credit filter를 새 State로 재명명하지 않는다.
  Cycle208의 supplied 문서·turn·화자 주소를 자생 route 증거로 세지 않는다.
```

## 먼저 보존할 성공원인

다중 환경에서 변하지 않는 예측법칙을 고르면 환경에만 우연히 붙은 feature를 버리고 재사용 가능한
relation type을 찾을 수 있다. learner=공유법칙, ledger=환경별 예외라는 역할분리에도 맞는다.

반면 과거 GLIM 성공에서 정확 selective Read가 된 원인은 환경 불변성이 아니었다. Cycle208의
turn-addressed event는 문서·발화차례·화자·역할 주소를 입력에서 받았을 때 100%였고 shifted turn과
deranged speaker에서 0%였다. 이는 exact address/content 분리가 작동한다는 양성이지만 address birth는 아니다.

## 문헌 성공계약 감사

### A. Invariant Causal Prediction for Block MDPs

Zhang 등은 여러 환경에서 observation distribution이 달라도 return에 대한 causal feature를 보존하는
state abstraction을 학습했다. 성공원리는 `환경마다 바뀌는 nuisance`와 `공유되는 latent dynamics/reward`를
분리하는 것이다.

그러나 입력계약은 multi-environment RL과 return/action 구조를 이미 가진다. 결과도 causal feature/state
abstraction이지, 같은 state type으로 활성화된 과거 occurrence 여러 개 중 하나를 current text query와
결속하는 주소가 아니다. Cycle42의 `유용한 Credit filter, State/address birth 아님` 판정을 바꾸지 않는다.

### B. mechanism sparsity와 weight-variant causal identifiability

Lachapelle 등은 latent factor가 관측 auxiliary variable·과거 latent factor에 희소하게 의존하거나 intervention을
받는다는 가정으로 factor를 consistency/permutation 범위에서 식별한다. 추정기는 VAE와 sparse causal graph를
쓴다. Liu 등은 추가 관측변수가 linear-Gaussian causal coefficient와 noise를 바꾸고 latent influence가
사라지는 reference condition이 있다는 가정 아래 latent causal variable을 permutation/scaling까지 식별한다.

보존할 원리는 **관측된 비대칭 변조가 latent type의 동치류를 줄인다**는 것이다. 하지만 두 방법 모두
auxiliary/intervention/reference condition을 받고 latent factor 좌표를 찾는다. 임의 occurrence row의 payload와
later query 사이의 공동주소는 주지 않는다. vector/VAE를 이산 표로 바꿔도 이 정보계약은 변하지 않는다.

### C. non-stationary state discovery

HDP-Flow는 동적 비정상 시계열에서 미지·가변 latent state를 찾고 자료집합 간 transferable state를 학습한다.
이는 시간변화 아래 type inventory를 갱신하는 데 유용하지만 normalizing flow와 variational inference 기반이며,
결과는 state distribution과 transition dynamics다. 같은 type의 개별 과거 사건을 inverse query로 읽는 route가 아니다.

## 개별행 순열 불변성 정리

환경 `E=e`, relation type `Z=z` 아래 동시에 살아 있는 관계행을

```text
A = {a_1, ..., a_m}
```

이라 하자. target 전에 관측한 raw prefix를 `X`라 하고, row-specific cue가 없어서 같은 type 행의 이름을
임의 순열 `pi`로 바꿔도 관측분포가 같다고 하자.

```text
P(X,E | A=a_i,Z=z) = P(X,E | A=a_j,Z=z)    for all i,j
```

그러면

```text
I(A ; X,E | Z=z) = 0
```

이고 최적 route 정확도는 사전확률이 균등하면 `1/m`, 일반적으로 `max_i P(A=a_i|Z=z)`를 넘지 못한다.
환경을 더 많이 관측해 `H(Z|X,E)`를 줄일 수는 있지만 `I(A;X,E|Z)`가 0인 한 동일 type 내부의 행 순열은
깨지지 않는다.

구체적으로 같은 type 두 행의 payload `v_1,v_2`를 서로 바꾸면 모든 environment-conditioned type count와
불변법칙은 그대로인데 정답 query-to-row mapping은 바뀐다. 따라서 환경 통계만으로 두 세계를 구별할 수 없다.
target이 나온 뒤 맞은 행을 표시하는 것은 Credit에는 쓰이지만 배치 시점의 route는 만들지 못한다. 이는
Cycle251의 prefix-identifiable route-credit 하한과 양립한다.

## 최강 GLIM 이식과 환원

```text
State:
  environment-invariant GLIM relation-law bank + environment/type count + exact occurrence residual ledger

Write(address,value):
  불변법칙은 relation type 후보만 정한다.
  같은 type의 address/value는 row-specific cue가 없으면 exact residual에 써야 한다.

Compose(S_A,S_B):
  fixed law/count는 합산 가능하고 residual ledger는 주소충돌을 검사해 union 가능하다.
  새 환경에서 type partition을 다시 학습하면 bounded exact Compose가 아니다.

Read(query,state):
  환경과 type은 후보행 집합을 좁힌다.
  같은 type 후보가 둘 이상이면 route residual·explicit address·literal key 중 하나가 추가로 필요하다.

Credit:
  worst-environment next-bit NLL + invariance penalty + law/search/type bits
  + occurrence route/index/value residual bits를 모두 센다.

LegalOutput:
  GLIM-C가 최종 legal joint를 보장한다. 이는 route 식별성 증거가 아니다.
```

따라서 이 설계는 견고한 **법칙 선택기 + 예외 장부**로는 유효하지만, 전체 GOAL 후보는 아니다. 환경 label을
문서·화자·시간 ID 그대로 ledger key로 쓰면 작동해도 supplied metadata/exact-address 계열이며, 환경 안의
모든 occurrence에 같은 prior를 뿌리면 Cycle228의 Z-only type Aggregate다.

## 근본·형식·공학·대조군 판정

```text
근본 구조:
  GLIM proper-part별 환경 안정성을 Boolean count로 보존할 수 있다.
  그러나 환경은 canonical 문자 구조가 아니라 corpus partition이므로 그 자체는 GLIM 고유가 아니다.

형식:
  환경 불변성은 type permutation을 줄일 수 있어도 within-type occurrence permutation을 깨지 못한다.
  exact selective Read에는 target 전 row-specific asymmetry가 필요하다.

공학:
  law bank가 반복 type count를 공유하면 장부를 줄일 수 있다.
  environment별 count, change-point, law search, residual route/index 비용을 함께 세야 한다.

matched controls:
  같은 문서·화자·시점 partition은 SHUFFLE/TOKEN에도 그대로 주어진다.
  TRUE만 이기려면 환경변화와 GLIM proper-part의 상호작용이 route residual까지 더 줄여야 한다.

generic 부분:
  domain adaptation, invariant risk/causal feature selection, change-point latent state, hierarchical counts.

GLIM 고유분:
  동일 환경변화가 raw C/J/T proper-part와 결합해 source와 query 양쪽에서 같은 occurrence key를
  TOKEN/SHUFFLE보다 짧게 재생성하는 부분. 현재 양성 없음.
```

## 판정

```text
맞음:
  환경 변이는 재사용 relation type을 고르고 spurious rule을 거르는 보조 신호가 될 수 있다.
  invariant law + exact exception ledger는 사용자의 learner/ledger 분리에 맞는 공학 구조다.

틀림:
  문서·화자·시간별 안정성만으로 같은 type의 개별 과거 관계행 주소가 생긴다.
  latent factor/state 식별을 occurrence-level Write/Read route 식별로 계산한다.
  environment ID를 exact key로 준 성공을 raw GLIM 자생 주소라고 부른다.

미확인:
  자연 raw text에 같은 type의 경쟁 행마다 다르게 작용하고 target 전에 관측되는 GLIM-owned 환경 반응이
  고질량으로 존재하는가.
```

이번 판정은 새 후보 READY가 아니라 새 **instance 식별성 경계**다. 코드·학습·CPU/GPU를 열지 않는다.

## 다음 비동형 조건

다음 문헌·자연증거는 단순 multi-environment type 안정성이 아니라 아래 순열파괴 조건을 보여야 한다.

```text
경쟁 occurrence a_i,a_j에 서로 다르게 작용하는 관측가능 변화 U가 target 전에 존재하고,
source-side response R_s(a_i,U)와 query-side response R_q(U)에서 같은 key가 재계산되며,
그 key는 문서/turn ID, exact literal copy, supplied role/parser, vector similarity가 아니고,
TRUE의 law+route+residual 총부호를 SHUFFLE/TOKEN보다 >=0.03 BPC 줄이며 natural mass >=5%다.
```

즉 다음 탐색은 `환경에 불변인 타입`이 아니라 **같은 타입의 두 행에 대한 차등 반응**으로 제한한다.

## 1차 출처

- Zhang et al., *Invariant Causal Prediction for Block MDPs*, ICML 2020:
  https://proceedings.mlr.press/v119/zhang20t.html
- Lachapelle et al., *Nonparametric Partial Disentanglement via Mechanism Sparsity*, JMLR 2026:
  https://www.jmlr.org/beta/papers/v27/24-0771.html
- Liu et al., *Identifying Weight-Variant Latent Causal Models*, JMLR 2026:
  https://www.jmlr.org/papers/v27/23-1023.html
- Tonekaboni et al., *HDP-Flow*, UAI 2025:
  https://proceedings.mlr.press/v286/tonekaboni25a.html

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE42_INVARIANT_CAUSAL_RULE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE94_TIER_IDENTITY_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE208_EXACT_SELF_CUE_SUCCESS_CAUSE_REAUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE228_RELATION_TYPE_AGGREGATE_REPEAT_BLOCK_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE236_THREE_VIEW_AIA_REPEAT_BLOCK_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE250_QUERY_SET_CONDITIONAL_LEDGER_CODE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE251_PREFIX_IDENTIFIABLE_ROUTE_CREDIT_BOUND_2026-08-30.md`

