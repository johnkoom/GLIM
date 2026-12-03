# GLIM4-P 연속탐색 Cycle 261 — 가변개수 latent set과 사건 origin 식별경계

작성일: 2026-08-30  
판정: NEW_VARIABLE_CARDINALITY_BOUND__RFS_AND_POINT_PROCESSES_MODEL_BIRTH_DEATH_BUT_UNLABELED_SUPERPOSITION_IDENTIFIES_ONLY_AGGREGATE_INTENSITY__PERSISTENT_TRAJECTORIES_REQUIRE_LABELS_OR_FULL_TRAJECTORY_HYPOTHESES__RAW_GLIM_PARTIAL_EMISSION_CANNOT_SUPPLY_THE_TWO_SIDED_LABEL__NO_READY_CANDIDATE

~~~text
CODE = NOT_WRITTEN
DATA_DOWNLOAD = NOT_RUN
TRAINING = NOT_RUN
CPU_ORACLE = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
~~~

## 활성 GOAL 카드

~~~text
활성 GOAL:
  raw GLIM 문자-비트와 legal execution/composition을 learner·ledger·predictor의 실제 연산으로 남기면서,
  동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 일반 predictor를 만든다.

현재 미해결 병목:
  ICA/IMA 계열은 source 수와 좌표가 sample 전체에서 고정된다.
  자연문서의 entity/event/relation occurrence는 수와 identity가 계속 생기고 사라진다.

이번 직접 메커니즘 질문:
  random finite set 또는 point process가 fixed source vector 없이 occurrence birth/death를 표현하면서,
  unlabeled sequential partial emission만으로 origin·trajectory·later query route까지 식별하는가.

GOAL 직접 측정값:
  raw GLIM prefix만으로 새 occurrence의 persistent label을 Write하고,
  segment Compose 뒤 later query가 같은 label을 target 전에 재생성해 단일 row를 Read하는가.

우회 방지:
  object tracking 정확도나 point-process likelihood를 목표로 바꾸지 않는다.
  가변 cardinality는 GLIM occurrence 주소의 생성·보존·선택 읽기 계약으로만 평가한다.
~~~

## 가변 cardinality가 실제로 해결하는 것

Random Finite Set(RFS)은 시점 k의 hidden state를 고정길이 vector가 아니라 유한집합으로 둔다.

~~~text
X_k = {x_k,1, ..., x_k,K_k}
K_k is random
~~~

따라서 object의 birth, survival, death와 동적으로 바뀌는 개수 K_k를 확률모형 안에 직접 넣을 수 있다.
이 점은 Cycle258~260의 fixed latent coordinate 한계를 실제로 제거한다.

그러나 `집합의 원소 수를 표현한다`와 `시간을 가로질러 같은 원소를 식별한다`는 다른 문제다.
Vo et al.의 LRFS 개요가 강조하듯, unlabeled multi-object state history만으로는 trajectory가 정해지지 않는다.
두 object가 접근·교차한 뒤 같은 현재 set을 만들면 다음 두 association이 동일한 관측 history와 양립한다.

~~~text
trajectory hypothesis H1: a0 -> a1, b0 -> b1
trajectory hypothesis H2: a0 -> b1, b0 -> a1

observed state sets under both:
  X0 = {a0,b0}
  X1 = {a1,b1}
~~~

LRFS의 해법은 object state에 distinct label을 붙이는 것이다.

~~~text
bold_x = (x, label)
common label = (birth_time, within_birth_index)
~~~

동일 label을 시간창 사이에 유지하면 trajectory를 연결할 수 있다. 즉 성공원리는
`가변 set` 자체가 아니라 **persistent distinct label을 state에 추가한 것**이다.

## labels 없는 다른 양성 — set of trajectories

García-Fernández et al.은 임의 label 대신 trajectory 전체를 RFS의 원소로 두는 대안을 보였다.

~~~text
trajectory X = (start_time, x_1:length)
multi-object state = finite set of full trajectories
~~~

이 표현은 arbitrary external ID 없이 association을 state 자체에 넣는다. 그러나 현재 state 하나만 저장하는
것이 아니라 start time과 과거 state sequence를 포함한 trajectory object 또는 그 posterior hypothesis를
보존한다. segment 경계의 association이 불명확하면 가능한 연결을 posterior에 함께 남겨야 한다.

따라서 두 RFS 해법은 같은 정보경계를 서로 다른 위치에서 지불한다.

~~~text
labeled RFS:
  persistent label이 association 정보를 운반한다.

set of trajectories:
  full trajectory/hypothesis가 association 정보를 운반한다.
~~~

둘 다 unlabeled current-state set에서 trajectory information을 공짜로 복원하지 않는다.

## Poisson superposition의 정확한 비식별 반례

독립 latent occurrence family가 각각 Poisson process를 만든다고 하자.

~~~text
N_i ~ PP(lambda_i(t))
observed N = union_i N_i with origin labels removed
~~~

Poisson superposition theorem에 의해 관측법칙은 다음 하나에만 의존한다.

~~~text
N ~ PP(lambda_total)
lambda_total(t) = sum_i lambda_i(t)
~~~

두 component만 있어도 임의의 허용 함수 delta에 대해

~~~text
lambda_1' = lambda_1 + delta
lambda_2' = lambda_2 - delta
~~~

가 nonnegative이면 같은 `lambda_total`과 정확히 같은 관측분포를 만든다. 즉 component 수·rate·event origin은
추가 제약 없이 식별되지 않는다.

component intensity가 이미 알려져 있어도 관측 event t_n의 origin은 일반적으로 확정값이 아니다.

~~~text
P(z_n=i | t_n, lambdas)
  = lambda_i(t_n) / sum_j lambda_j(t_n)
~~~

이 posterior가 1이 되려면 그 event 위치에서 다른 component intensity가 0이어야 한다. 이는 결국
Cycle217의 exclusive observation 또는 Cycle259의 disjoint/sparse support 조건이다.

Linderman과 Adams의 Hawkes augmentation도 event cause `z_n`을 관측에서 얻는 label로 두지 않고,
background 또는 앞선 event 중 하나를 가리키는 **latent random variable**로 추가한다. 이 변수를 sampling해
추론할 수 있다는 사실은 unique causal parent가 raw event stream에 표시됐다는 뜻이 아니다.

## nonparametric allocation도 occurrence route는 만들지 않는다

Ding et al.의 BaNPPA는 latent rate function 수를 무한혼합으로 두고 필요한 수를 자동 선택한다. 이는
fixed K를 버리는 양성이다. 하지만 원 모형은 latent function volume, mixture weight, sequence scale 사이에
같은 intensity를 만드는 연속 재매개변수화가 있어 unidentifiable하다. 논문은 각 latent function volume을
제약하고 size-biased ordering을 넣어 이 문제를 줄인다.

여기서 식별되는 대상도 여러 sequence가 공유하는 **rate-function type**이지 개별 event occurrence의
persistent trajectory label이 아니다. normalization/order prior는 source-side type factorization을 고정할 뿐,
later query가 어느 과거 event row를 읽을지 정하지 않는다.

## raw GLIM stream은 object-wise measurement set이 아니다

RFS tracking의 관측은 시점별 measurement set이다.

~~~text
hidden:       X_k = set of objects
observation:  Z_k = set of object-generated measurements + clutter
~~~

raw autoregressive GLIM은 다르다.

~~~text
hidden:       many live entity/event/relation occurrences
observation:  one next legal character/choice event
~~~

한 GLIM bit/문자는 여러 live relation, local syntax, discourse가 함께 만든 many-to-one 방출이다.
각 hidden occurrence가 자기 measurement 하나를 동시에 내지 않으며, 언급되지 않은 occurrence는 관측부분을
전혀 만들지 않는다. character boundary와 C/J/T part는 surface emission의 구획이지 semantic object detection이 아니다.

문장·mention을 detection으로 바꾸면 mention boundary와 mention-to-entity association이 필요하다. 전자는 parser,
후자는 바로 풀려던 coreference/relation route다. RFS 필터는 이 association uncertainty를 계산하는 장치이지
raw GLIM에서 association evidence를 새로 만드는 장치가 아니다.

## GLIM이 줄 수 있는 유일한 intrinsic label과 그 한계

GLIM-C 실행기는 모든 관측 choice event에 정확한 순서주소를 줄 수 있다.

~~~text
label_event = (document, character_index, legal_choice_ordinal)
~~~

이 label은 OOV에서도 정의되고 segment B의 index에 `length(A)`를 더하면 Compose할 수 있다. 즉 GLIM은
**관측 event provenance**를 손실 없이 만들 수 있다. 이는 보존할 양성이다.

그러나 semantic occurrence의 birth가 어느 event인지 raw compiler는 모른다. 모든 event를 row로 쓰면 원 stream의
position ledger이고, later query는 source position label을 포함하지 않는다.

~~~text
source event -> label_event       possible
query prefix -/-> label_event     missing
~~~

query와 모든 event를 비교하면 attention/all-row scan, content similarity, suffix ledger가 된다. exact literal
inverted index를 쓰면 TOKEN에서도 같은 cache다. 따라서 event label은 Write identity를 줄 수 있지만 Read route는 아니다.

## 종이 후보 — GLIM Labeled Event-Set Ledger

~~~text
이름:
  GLESL (GLIM Labeled Event-Set Ledger)

State:
  GLIM-C state
  + live rows {(label_i, value_i, survival_i)}
  + association hypothesis posterior H.

Write(address,value):
  relation birth detector가 현재 GLIM event를 새 row로 판정하면
  address=(event position, within-event index)를 쓰고 value를 보존한다.
  raw compiler에는 relation birth detector가 없고, point-process origin은 latent다.

Compose(S_A,S_B):
  event positions는 offset-renaming 후 union 가능하다.
  A의 live row와 B의 detections 사이 association이 없으면 모든 compatible matching을 남겨야 한다.
  persistent labels가 이미 있거나 full trajectory hypotheses를 보존할 때만 exact하다.

Read(query,state):
  query가 persistent label을 내면 direct Read한다.
  raw later mention은 birth-time label을 내지 않으므로 association likelihood를 모든 live row와 비교해야 한다.

Credit:
  next legal-choice likelihood를 association hypotheses 위에서 marginalize할 수 있다.
  exchangeable rows는 같은 posterior/credit을 받아 unique identity가 생기지 않는다.

LegalOutput:
  marginal predictive score를 GLIM-C legal branch에 넣어 합법문자 전체 확률합 1을 보장할 수 있다.
  이는 missing origin·route를 고치지 않는다.
~~~

## Compose 반례

segment A 끝에 같은 type의 live row `r1,r2`가 있고 segment B 시작에 detection `d1,d2`가 있다고 하자.
surface likelihood와 transition law가 대칭이면 두 matching이 같은 확률이다.

~~~text
M1 = {(r1,d1),(r2,d2)}
M2 = {(r1,d2),(r2,d1)}
~~~

unlabeled union은 M1/M2를 합쳐 trajectory를 잃는다. 한 matching만 고르면 근거 없는 hard association이고,
둘 다 남기면 hypothesis state가 증가한다. persistent label을 B에 미리 넣으면 Compose는 되지만 필요한 address를
입력으로 공급한 것이다.

따라서 associative set union은 cardinality를 합성하지만 occurrence trajectory를 합성하지 않는다.

## 정보·공학 경계

~~~text
K live occurrence rows:
  persistent distinct labels alone require growing identity information.

m ambiguous cross-boundary rows:
  exact association can require up to m! matching hypotheses.

set-of-trajectories:
  each element stores start time and a history sequence; total history grows with observations.
~~~

pruning, merging, moment matching은 계산을 줄일 수 있지만 arbitrary future query에 필요한 identity를 버릴 수 있다.
RFS 문헌도 multi-object posterior가 object·measurement·scan 수에 따라 계산 병목을 가진다고 명시한다.
작은 learned parameter 수를 ledger/posterior 저장량과 혼동하면 안 된다. 불규칙 assignment·hypothesis update의
same-device GPU/CPU 우위도 현재 증거가 없다.

## 성공 원리 기반 보존·환원 카드

~~~text
검증된 성공 원리 A:
  variable-cardinality set은 fixed source slot 없이 birth/death를 표현한다.

검증된 성공 원리 B:
  persistent label 또는 full trajectory state가 있으면 identity를 시간창 사이에 보존한다.

사용하는 GLIM 근본 구조:
  legal choice event와 boundary에 canonical provenance label을 줄 수 있다.

형식 계약:
  event label offset-renaming은 exact Compose 가능.
  semantic trajectory Compose는 cross-boundary association 없이는 불가능.

공학 경로:
  label이 query에 주어지면 direct row Read 가능.
  label 추론이 필요하면 O(K) association 또는 multi-hypothesis ledger가 돌아온다.

generic 부분:
  RFS/point-process Bayes filtering, birth/survival/death, event timestamps, data association.

GLIM 고유분:
  forced transition을 제외한 legal choice provenance와 OOV part path.
  이것이 semantic label transport를 controls보다 싸게 한다는 증거는 없음.

미확인 주장:
  natural raw GLIM stream이 source와 query 양쪽에 같은 endogenous occurrence mark를 실어 보낸다.
~~~

가장 가까운 과거 경계는 Cycle94의 occurrence-identity 삼분법, Cycle217의 two-sided anchor,
Cycle255의 object-separable observation이다. 이번 결과는 같은 실험을 반복하지 않고, fixed-K를 실제로 제거한
RFS/point-process에서도 `cardinality != identity != query route`임을 exact superposition과 trajectory 표현으로 확정한다.

## matched TRUE/SHUFFLE/TOKEN 예측

~~~text
TRUE:
  canonical GLIM legal-choice event labels + 동일 RFS/association budget

SHUFFLE:
  matched shuffled code legal-choice event labels + 동일 budget

TOKEN:
  token/character position labels + 동일 budget
~~~

birth/death filtering과 positional label 이득은 세 arm이 모두 소유한다. TRUE 소유권은 canonical proper-part가
source/query 동일 label을 더 적은 route bits로 만들고 nonlocal prediction을 개선할 때만 인정한다.

~~~text
필수 미래 gate:
  two-sided label reconstruction accuracy: TRUE > controls
  selective nonlocal legal-choice mass >= 5%
  TRUE - best(SHUFFLE,TOKEN) >= 0.03 BPC
  label + trajectory/hypothesis + residual 총저장량 포함
  same-device latency/memory/energy 측정
~~~

현재는 query label mechanism이 없어 실행 가능한 gate가 아니다.

## 최종 판정

~~~text
State       = VARIABLE_CARDINALITY_DEFINED / IDENTITY_GROWS
Write       = EVENT_POSITION_ONLY / SEMANTIC_BIRTH_FAIL
Compose     = EVENT_OFFSETS_PASS / TRAJECTORY_ASSOCIATION_FAIL
Read        = FAIL (later query lacks persistent label)
Credit      = FAIL (symmetric association posterior)
LegalOutput = CONDITIONAL_PASS

F1-F14 repetition = NO_NEW_RUN
natural nonlocal mass = NOT_ESTABLISHED
matched TRUE/SHUFFLE/TOKEN ownership = NOT_TESTABLE_BEFORE_ROUTE
READY_FOR_APPROVAL = NO
~~~

판정은 다음과 같다.

~~~text
NEW_VARIABLE_CARDINALITY_BOUND__RFS_AND_POINT_PROCESSES_MODEL_BIRTH_DEATH_BUT_UNLABELED_SUPERPOSITION_IDENTIFIES_ONLY_AGGREGATE_INTENSITY__PERSISTENT_TRAJECTORIES_REQUIRE_LABELS_OR_FULL_TRAJECTORY_HYPOTHESES__RAW_GLIM_PARTIAL_EMISSION_CANNOT_SUPPLY_THE_TWO_SIDED_LABEL__NO_READY_CANDIDATE
~~~

variable-cardinality set은 source 개수 문제를 해결하는 표현으로 보존한다. 그러나 occurrence 주소 생성기는 아니다.
다음 비동형 감사는 Hawkes/cluster branching의 **endogenous genealogical mark**가 관측 event만으로 unique parent와
persistent child address를 식별하는지 확인한다. type-level excitation parameter 식별과 event-level lineage 식별을
분리하고, prefix에서 parent posterior entropy가 0이 아니면 즉시 닫는다.

## 1차 출처

- Vo et al., *An Overview of Multi-Object Estimation via Labeled Random Finite Set*: https://arxiv.org/abs/2409.18531
- García-Fernández et al., *Multiple Target Tracking Based on Sets of Trajectories*: https://arxiv.org/abs/1605.08163
- Linderman and Adams, *Discovering Latent Network Structure in Point Process Data*, ICML 2014: https://proceedings.mlr.press/v32/linderman14.html
- Ding et al., *Bayesian Nonparametric Poisson-Process Allocation for Time-Sequence Modeling*, AISTATS 2018: https://proceedings.mlr.press/v84/ding18a.html
