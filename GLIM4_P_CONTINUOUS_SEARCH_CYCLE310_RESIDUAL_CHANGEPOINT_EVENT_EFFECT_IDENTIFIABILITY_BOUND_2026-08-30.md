# GLIM4-P continuous search — Cycle 310

## 주제

raw GLIM next-choice prediction residual의 discrete change points를 low-level `Happens` 후보로 만들고,
반복 residual-response pairs에서 fluent initiation/termination effect를 self-supervised하게 식별할 수 있는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  Cycle309 sparse-change fluent memory는 supplied event/predicate/identity가 있을 때만 작동한다.

후보의 직접 메커니즘:
  legal-choice surprisal spike 또는 pre/post predictive-law shift를 boundary로 잡고,
  recurrent boundary signatures를 event type과 fluent delta로 묶는다.

직접 측정값:
  boundary precision/recall without labels, event type count/description bits, effect polarity identifiability,
  active-fluent query accuracy, State growth, Compose error, TRUE/SHUFFLE/TOKEN ownership.

성공 시 달라지는 것:
  Event Calculus의 supplied `Happens/Initiates/Terminates`를 raw next-loss에서 자생시킨다.

범위 보존:
  generic distribution change detection과 semantic event/effect grounding을 분리한다.
```

## 성공 원리에서 유도한 최강 가설

```text
검증된 성공 원리 A:
  Cycle309의 current fluent map은 unchanged intervals를 exact하게 잊을 수 있다.

검증된 성공 원리 B:
  미래 prediction error는 어떤 retained state가 불충분한지 Credit 신호를 줄 수 있다.

사용하는 GLIM 근본 구조:
  prefix-free legal choice events와 exact branch surprisal.

새 상태 불변량 후보:
  pre/post predictive law가 달라지는 boundary event와 그 event가 바꾸는 persistent fluent delta.

고유 예측:
  canonical GLIM proper-part/choice transitions가 TOKEN/SHUFFLE보다 적은 reusable event-effect types를 만든다.

가장 싼 반례:
  residual이 rare spelling과 semantic transition을 구별하지 못하거나,
  같은 observations에 반대 fluent polarity/effect explanation이 존재하면 닫는다.
```

## 문헌상 실제 양성

Bayesian Online Changepoint Detection은 generative parameters가 change point 전후 독립이라는 model과 hazard prior 아래
마지막 change 이후 run length posterior를 online message passing으로 계산한다.

- Adams·MacKay, *Bayesian Online Changepoint Detection*:
  https://arxiv.org/abs/0710.3742

Event Segmentation Theory와 predictive segmentation 연구는 prediction error가 perceptual event boundary와 상관되고,
error-gated recurrent state update가 주어진/구성된 event sequence에서 segmentation을 도울 수 있음을 보였다.

- Reynolds·Zacks·Braver, *A Computational Model of Event Segmentation from Perceptual Prediction*:
  https://doi.org/10.1080/15326900701399913
- Zacks et al., *Prediction Error Associated with the Perceptual Segmentation of Naturalistic Events*:
  https://doi.org/10.1162/jocn_a_00078

따라서 residual spike 또는 predictive parameter shift가 **현재 predictor가 더 이상 맞지 않는 boundary 후보**라는 것은
real generic positive다. residual은 boundary proposal/gating signal로 쓸 수 있다.

## 결정적 식별가능성 경계

### 1. prediction error는 boundary의 원인을 식별하지 않는다

관측 `x_t`와 predictor `p_theta(x_t|x_<t)`에서

```text
r_t = -log p_theta(x_t | x_<t)
```

를 계산할 수 있다. 큰 `r_t`는 다음을 모두 포함한다.

```text
true latent regime change
rare but same-regime observation
predictor underfit or stale parameters
orthographic/lexical novelty
source or topic switch
noise and ambiguity
```

동일 residual trace만으로 어느 원인인지 구별할 수 없다. hazard, emission family, minimum duration, threshold나
event-model architecture가 구별을 공급하면 그것은 추가 inductive bias다.

### 2. boundary를 맞혀도 fluent와 effect polarity는 비식별이다

어떤 hidden fluent `F`가 event `e`에서 false에서 true가 됐다고 하자. 다음 재명명은 관측분포를 바꾸지 않는다.

```text
F' = not F
Initiates(e,F)   <-> Terminates(e,F')
Terminates(e,F)  <-> Initiates(e,F')
query Holds(F)   <-> query not Holds(F')
```

즉 unanchored observation만으로 `F가 시작됨`과 `not-F가 종료됨`을 구별할 수 없다. event/fluent labels의 permutation도
동일 likelihood를 낸다. 더 일반적으로 같은 observation distribution을 만드는 여러 latent factorization이 존재한다.
unsupervised disentanglement가 inductive bias 없이 식별되지 않는다는 알려진 하한과 같은 구조다.

- Locatello et al., *Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations*:
  https://proceedings.mlr.press/v97/locatello19a.html

next-bit likelihood는 predictive regime을 학습할 수는 있어도 그 regime을 `entity E의 relation R가 시작/종료`라고 의미적으로
고정하지 않는다.

### 3. 반복 residual-response를 묶는 route가 새로 필요하다

boundary 이후 future distribution change를 signature로 쓰려면 어떤 past boundaries가 같은 event인지 묶어야 한다.

```text
exact surrounding GLIM substring -> suffix/pattern dictionary·episodic ledger
fixed surface features            -> finite pattern bank·spanner
future distribution vector        -> PSR/HMM/neural latent/vector body
symbolic rule over context        -> ILP/RAPI/program search
entity/predicate label            -> supplied teacher/schema
```

residual은 `업데이트할 때`를 제안하지만 `어느 address에 어떤 persistent value를 쓸지`는 주지 않는다. 이는 GIRH와
Predictive Error Clock에서 이미 확인된 F5다.

### 4. GLIM legal alternative는 semantic intervention이 아니다

choice state에서 0/1 양 branch가 legal하다는 사실은 두 철자 continuation이 가능한 것을 뜻한다. 한 branch를 다른 branch로
교환하면 이후 문장이 바뀌지만, 이는 same semantic world에서 relation 하나만 조작한 `do(F:=v)`가 아니다.

counterfactual effect를 식별하려면 나머지 context/world를 고정한 paired interventions 또는 구조 causal assumptions가 필요하다.
단일 corpus의 관측 continuation만으로 unseen alternative의 semantic effect direction을 알 수 없다.

### 5. exact online changepoint state도 일반 fixed-size가 아니다

BOCPD는 possible run lengths `0..t`의 posterior와 각 run hypothesis의 sufficient statistics를 유지한다. exact posterior support는
time과 함께 늘 수 있다. pruning/windowing으로 줄이면 approximation error를 명시해야 한다.

segment `B`의 boundaries도 incoming run length/model posterior에 의존한다. exact independent Compose를 하려면 B를 모든 incoming
hypotheses에 대한 transformer로 저장하거나 raw B를 replay해야 한다. fixed known pre/post models의 CUSUM-like statistic은 작을 수
있지만 supplied regime laws이며 semantic memory가 아니다.

### 6. 로컬 직접 실험이 이미 GLIM ownership을 반증했다

Predictive Error Clock 10M은 exact event-time compression에서 큰 generic gain을 냈다.

| arm | EVENT-RAW gain BPC | 8-event span median |
|---|---:|---:|
| TRUE | `+0.422521` | 70 bits |
| SHUFFLE | `+0.505156` | 70 bits |
| TOKEN | `+0.591585` | 75 bits |

TRUE 이득이 SHUFFLE보다 `0.082635`, TOKEN보다 `0.169064 BPC` 작았다. 오류는 canonical relation이 아니라
generic predictor failure를 표시했다. GIRH도 frozen order-20 surprise boundary가 의미 write와 어긋나 `+0.188036 BPC` 악화됐고,
update 수 `40.93x` 감소가 실제 속도 `1.75x`로만 이어졌다.

따라서 residual threshold, window, hazard, event span, predictor order나 clustering 폭을 바꿔 같은 가설을 재시험하지 않는다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  predictor state + residual/change-point posterior + event type bank + optional active fluent map.
  exact run hypotheses나 learned type bank는 일반적으로 data와 함께 자란다.

Write(address,value):
  residual spike는 boundary time을 쓸 수 있다.
  fluent/entity/relation address와 initiate/terminate value polarity를 식별하지 못한다.

Compose(S_A,S_B):
  fixed known regime detector는 scan/transition composition이 가능하다.
  adaptive posterior와 event clustering은 incoming predictor/run hypotheses 또는 replay를 요구한다.

Read(query,state):
  current predictive regime는 읽을 수 있다.
  semantic fluent key와 source/entity-specific relation query가 없다.

Credit:
  residual은 predictor misfit와 update timing의 Credit다.
  semantic address, event type, effect direction의 Credit는 아니다.

LegalOutput:
  GLIM-C가 legal choice probability를 정규화한다. residual gating과 별개다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  raw GLIM legal choice에서 exact surprisal을 계산할 수 있다.
  canonical proper-part가 nonlocal semantic boundary를 표시한다는 증거는 없고 local control은 이미 실패했다.

형식 계약:
  distribution change와 semantic event grounding을 분리한다.
  complement/permutation-equivalent latent fluents는 next-loss만으로 식별되지 않는다.

공학 경로:
  sparse updates는 arithmetic count를 줄일 수 있지만 every-bit predictor, detector, clustering과 irregular routing 비용을 센다.
  local GIRH 실측에서 40.93x update 감소가 1.75x speedup에 그쳤다.

generic 부분:
  BOCPD, CUSUM, event segmentation, HMM/PSR, residual gating, latent clustering.

GLIM 고유분:
  legal choice clock뿐이다. Predictive Error Clock에서 matched controls보다 ownership이 낮았다.

미확인 주장:
  GLIM-native observable witness가 event/fluent polarity와 persistent identity를 controls보다 먼저 고정하는지.
```

## 전체 실패사 환원

```text
새 핵심 연산:
  prediction residual로 boundary를 제안하고 pre/post response를 event type으로 묶는다.

가장 가까운 과거 계열:
  F5 surprise-is-importance, Predictive Error Clock, GIRH, Cycle251 residual route,
  Cycle300 error-guided state refinement, HMM/CSSR predictive state.

같은 상태 불변량:
  generic predictor error-gated update + learned/pattern event bank.

실패 원인:
  update timing은 주지만 semantic address/value/effect polarity를 주지 않고 controls에 더 유리했다.

비동형 차이:
  Cycle309 active fluent map과 결합해 persistent state를 명시했다.

코드 전 반례:
  F와 not-F, initiate와 terminate를 함께 바꾼 두 models가 같은 observation likelihood를 낸다.
```

Cycle309 memory를 뒤에 붙여도 missing event/fluent grounding은 바뀌지 않는다. 따라서 new component 조합이 아니라 sealed
residual gate의 수리판이다.

## 최종 판정

`BLOCKED_REPEAT__RESIDUAL_CHANGEPOINT_EVENT_EFFECT_GROUNDING_REPAIRS_SEALED_SURPRISE_GATE__PREDICTION_ERROR_OR_BAYESIAN_CHANGEPOINT_POSTERIOR_CAN_BE_A_REAL_GENERIC_BOUNDARY_PROPOSAL_AND_UPDATE_TIMING_SIGNAL_WHEN_A_HAZARD_EMISSION_FAMILY_OR_EVENT_MODEL_IS_SUPPLIED__THE_SAME_RESIDUAL_IS_COMPATIBLE_WITH_A_TRUE_REGIME_CHANGE_RARE_SAME_REGIME_EVENT_PREDICTOR_UNDERFIT_ORTHOGRAPHIC_NOVELTY_TOPIC_SWITCH_NOISE_AND_AMBIGUITY__EVEN_A_CORRECT_BOUNDARY_DOES_NOT_IDENTIFY_A_FLUENT_OR_EFFECT_POLARITY_BECAUSE_COMPLEMENTING_THE_FLUENT_AND_SWAPPING_INITIATES_WITH_TERMINATES_PRESERVES_THE_OBSERVATION_MODEL_AND_LATENT_EVENT_LABELS_CAN_BE_PERMUTED__GROUPING_REPEATED_RESIDUAL_RESPONSES_REQUIRES_AN_EXACT_PATTERN_LEDGER_FIXED_SPANNER_PSR_HMM_VECTOR_STATE_SYMBOLIC_PROGRAM_SEARCH_OR_SUPPLIED_SCHEMA__A_LEGAL_GLIM_BRANCH_SWAP_IS_A_TEXTUAL_ALTERNATIVE_NOT_A_CONTROLLED_SEMANTIC_INTERVENTION__EXACT_ONLINE_CHANGEPOINT_INFERENCE_CAN_RETAIN_GROWING_RUN_LENGTH_HYPOTHESES_AND_DOES_NOT_SUPPLY_A_FIXED_SEGMENT_COMPOSE__LOCAL_PREDICTIVE_ERROR_CLOCK_ALREADY_GAINED_0_422521_BPC_ON_TRUE_BUT_MORE_ON_SHUFFLE_0_505156_AND_TOKEN_0_591585_AND_GIRH_SURPRISE_GATING_WORSENED_BPC__RESIDUAL_CREDIT_MARKS_PREDICTOR_MISFIT_OR_UPDATE_TIME_NOT_SEMANTIC_ADDRESS_VALUE_IDENTITY_OR_CAUSAL_EFFECT__GLIM_C_ONLY_SUPPLIES_THE_LEGAL_CHOICE_CLOCK__F5_CYCLE251_CYCLE300_AND_PREDICTIVE_ERROR_CLOCK_REPEAT__NO_NEW_GLIM_OWNED_INVARIANT__NO_READY_CANDIDATE`

상태는 `BLOCKED_REPEAT__SURPRISE_BOUNDARY_IS_NOT_EVENT_EFFECT_GROUNDING__NO_READY_CANDIDATE`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 311

abductive Event Calculus·minimal-change explanation을 감사한다. 직접 관측되는 fluent-value checkpoints 사이를 설명하는 최소
initiation/termination event set을 역으로 추론하면 residual threshold 없이 sparse event를 birth할 수 있는지 본다. supplied fluent
observations/effect vocabulary, complement symmetry, multiple equal-cost explanations, ILP/SAT search, history/provenance ledger 또는
TOKEN 동형이면 닫는다.
