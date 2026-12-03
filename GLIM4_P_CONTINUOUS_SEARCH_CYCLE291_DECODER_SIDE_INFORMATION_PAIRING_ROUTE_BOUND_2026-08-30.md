# GLIM4-P 연속탐색 Cycle 291 — decoder side information의 pairing·route 경계

작성일: 2026-08-30  
상태: `NEW_DECODER_SIDE_INFORMATION_CONDITIONAL_RATE_POSITIVE__PAIRED_INDEX_AND_QUERY_LAW_REMAIN__INVERTIBLE_CODE_RATE_INVARIANT__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. GOAL 관문

Cycle290의 point-query 하한은 later query가 index만 주고 answer에 관한 추가정보는 주지 않는 경우였다. 이번에는
source relation `X`를 기억에 쓸 때 future query `Y`를 모르지만, Read 시점에는 Y가 decoder side information으로
주어져 conditional memory rate를 줄일 수 있는지 감사한다.

```text
활성 GOAL 병목:
  source occurrence와 later query의 같은 relation을 raw GLIM에서 자생적으로 묶고,
  value를 작은 memory로 보존·선택 읽는 법.

직접 메커니즘 후보:
  Write는 X의 bin/syndrome만 저장하고 Read는 later Y와 결합해 X 또는 f(X,Y)를 복원.

직접 관문:
  paired sample index, joint law, query function, codebook와 route 비용을 공짜로 두지 않는다.
```

## 1. 문헌의 실제 양성

Slepian-Wolf는 correlated memoryless source `(X_i,Y_i)`가 좌표별로 정렬돼 있을 때, separate encoder가 상대 source를
보지 않아도 joint decoder가 asymptotically lossless하게 복원할 수 있음을 보인다. decoder가 Y 전체를 가진 X coding의
특수 경우 rate는 `H(X|Y)`까지 내려갈 수 있다.

Wyner-Ziv는 encoder가 Y를 보지 못하고 decoder만 Y를 볼 때 distortion D로 X를 복원하는 rate를 characterizes한다.

```text
R_WZ(D) = min [ I(X;U) - I(Y;U) ]
subject to U - X - Y and reconstruction x_hat = f(U,Y)
```

따라서 **later side information이 source memory rate를 실제로 줄일 수 있다**는 명제는 맞다. zero-error variant에서는
같은 Y와 양립하면서 서로 다른 정답을 내는 X끼리 confusable하며, characteristic graph의 coloring/graph entropy가 필요한
rate를 결정한다.

## 2. GLIM memory로 옮기면 생기는 pairing 비용

정보이론 모델의 `(X_i,Y_i)`는 index i로 이미 paired되어 있다. language stream에서는 source relation occurrence가 여러 개고,
later query가 어느 occurrence를 묻는지가 바로 semantic route다.

```text
source side: X_1, X_2, ..., X_K
later query: Y asks about one unknown X_I

필요:
  I를 current Y에서 계산하는 law
  또는 모든 candidate I와 compatibility를 저장한 support/index
```

paired block를 미리 주면 route oracle이다. 모든 pair edge를 저장하면 incidence ledger다. 후보 list만 주면 Cycle225,
adaptive lookup이면 Cycle226이다. Slepian-Wolf syndrome은 paired value payload를 줄일 수 있지만 어느 syndrome block을 Y와
결합할지 정하는 semantic address를 발명하지 않는다.

## 3. full-map formulation도 route를 지우지 않는다

X를 한 occurrence가 아니라 full relation map 전체로 두고 Y를 current query로 두면 formal pairing은 피할 수 있다.
그러나 decoder가 원하는 것은 `f(X,Y)`다. zero-error functional compression은 같은 Y에서 다른 f를 내는 X를 구별하는
characteristic graph를 먼저 정의해야 한다.

```text
characteristic edge:
  같은 possible Y와 양립하고 f(X,Y) != f(X',Y)인 두 source states
```

이 graph는 query-answer function과 joint support를 이미 알고 있어야 한다. raw GLIM next-loss에서 이를 학습하면 predictive
quotient/query-program/learner-ledger 계열이고, graph edge를 occurrence별로 저장하면 relation ledger다.

즉 side information coding은 query가 정의된 뒤의 최적 부호화다. query birth와 semantic grounding의 독립 정보원은 아니다.

## 4. invertible code의 conditional-rate 불변성

canonical GLIM code `phi`와 matched TOKEN/SHUFFLE code가 각각 X와 Y를 가역적으로 표현하고 decoder가 full code를 볼 수
있다고 하자. 전단사 치환은 joint distribution의 정보량을 바꾸지 않는다.

```text
H(phi(X) | phi(Y)) = H(X | Y)
I(phi(X); phi(Y)) = I(X;Y)
```

따라서 asymptotic Slepian-Wolf/Wyner-Ziv 최적률 자체는 GLIM ownership을 주지 않는다. TRUE가 이길 수 있는 곳은
다음뿐이다.

1. finite sample에서 canonical proper-part가 더 작은 codebook/decoder law를 만든다.
2. restricted causal decoder에서 source/query 양쪽의 same relation cue를 더 싸게 계산한다.
3. 같은 distortion에서 route+syndrome+decoder total bits/operations가 controls보다 작다.

현재 자연 비국소 관계에서 이 셋을 만족한 증거는 없다.

## 5. literal cue와 semantic cue의 분리

```text
Y가 source literal key를 그대로 반복:
  exact self-cue/LCC/Infini-gram. route는 관측되지만 semantic paraphrase가 아님.

Y가 GLIM proper-part만 반복:
  여러 source가 충돌해 candidate list가 생김. final selector/index 필요.

Y가 semantic paraphrase:
  correlation law를 learned binder/vector/parser가 제공하거나 pair support를 저장해야 함.

Y가 answer 자체를 포함:
  memory가 필요 없는 trivial query이며 nonlocal memory 증거가 아님.
```

canonical code가 literal cue를 작게 실행하는 것은 GLIM-C/장부 양성이지만 general semantic relation Read로 확대할 수 없다.

## 6. online Compose 경계

Slepian-Wolf/Wyner-Ziv 정리는 long iid paired blocks와 known joint law에서 asymptotic code를 준다. GLIM-P는 online causal
Write와 arbitrary segment Compose가 필요하다.

```text
State:
  GLIM-C + source syndrome/bin + codebook/joint-law state + block alignment + route/index residual.

Write(address,value):
  paired coordinate가 known이면 X bin을 update.
  semantic address birth는 없음.

Compose(S_A,S_B):
  fixed aligned linear syndromes는 concatenate/XOR 가능.
  cross-segment X-Y pairing과 learned codebook posterior는 boundary interface가 필요.

Read(query,state):
  correct paired block와 Y가 있으면 X 또는 f(X,Y)를 decode.
  pair를 모르면 list/scan/index가 필요.

Credit:
  decoded distortion/NLL은 syndrome code를 학습할 수 있음.
  어떤 source write가 current Y와 paired됐는지 credit route는 별도.

LegalOutput:
  decoded answer를 GLIM-C legal branch로 normalize 가능.
```

## 7. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  future query가 value와 correlated side information을 재제공하면 raw value보다 residual만 저장할 수 있다.

검증된 성공원리 B:
  address와 value를 분리하고 current query로 필요한 row를 고르면 sparse memory가 가능하다.

사용하는 GLIM 근본 구조:
  source와 query의 canonical proper-part를 같은 discrete decoder operand로 직접 쓸 수 있음.

형식 계약:
  joint law, pairing, distortion, zero/vanishing-error, block alignment와 causal Compose를 구분해야 함.

공학 경로:
  syndrome bits뿐 아니라 codebook, route, block buffer, decoder probes와 latency를 total cost로 센다.

generic 부분:
  Slepian-Wolf, Wyner-Ziv, characteristic-graph functional compression.

GLIM 고유분:
  same source-query law의 finite description/causal execution cost를 controls보다 줄이는 proper-part.

미확인:
  raw natural text가 paired semantic side information을 GLIM proper-part로 고질량 재방출한다.
```

## 8. 과거 실패 환원

```text
paired source-query index            -> supplied route oracle / Cycle58·250
literal repeated side information   -> exact self-cue/LCC/Infini-gram
small candidate list                 -> Cycle225 list Gather
characteristic support graph         -> incidence/relation ledger or supplied schema
learned query-answer function        -> predictive quotient/program search
conditional residual + exceptions   -> learner-ledger split / Cycle166·215
full invertible recoding             -> entropy invariance / Cycle10·272
```

이번 Cycle의 새 진전은 side information이 memory value rate는 줄일 수 있지만 semantic pairing rate를 없애지 않으며,
full invertible GLIM code의 information-theoretic optimum은 controls와 같다는 분리다.

## 9. 판정

```text
맞음:
  decoder-only correlated side information은 lossless/lossy source coding rate를 실제로 줄일 수 있다.
  correct pair와 joint law가 있으면 syndrome-style memory는 raw value ledger보다 작아질 수 있다.

틀림:
  side information coding이 source-query semantic pairing을 스스로 발견한다.
  Slepian-Wolf bin이 어느 past occurrence를 current query가 묻는지 알려 준다.
  invertible canonical GLIM recoding만으로 ideal conditional rate가 TOKEN보다 낮아진다.

미확인:
  restricted causal decoder에서 GLIM proper-part가 matched controls보다 source-query route와 residual을 함께 줄인다.
```

최종 판정은

`NEW_DECODER_SIDE_INFORMATION_BOUND__SLEPIAN_WOLF_AND_WYNER_ZIV_PROVE_THAT_CORRELATED_DECODER_SIDE_INFORMATION_CAN_REDUCE_LOSSLESS_OR_LOSSY_SOURCE_MEMORY_RATE_EVEN_WHEN_THE_ENCODER_DOES_NOT_OBSERVE_THAT_SIDE_INFORMATION__ZERO_ERROR_FUNCTIONAL_COMPRESSION_CHARACTERIZES_REQUIRED_DISTINCTIONS_THROUGH_A_QUERY_DEPENDENT_CONFUSABILITY_GRAPH__THESE_ARE_REAL_CONDITIONAL_MEMORY_POSITIVES__BUT_THE_THEOREMS_BEGIN_WITH_COORDINATE_PAIRED_X_Y_SAMPLES_A_KNOWN_JOINT_LAW_AND_A_DEFINED_RECONSTRUCTION_OR_QUERY_FUNCTION__IN_LANGUAGE_THE_MAP_FROM_A_LATER_QUERY_TO_THE_RELEVANT_SOURCE_OCCURRENCE_IS_THE_MISSING_SEMANTIC_ROUTE__A_SYNDROME_COMPRESSES_PAIRED_VALUE_PAYLOAD_BUT_DOES_NOT_CREATE_THAT_ROUTE__FORMULATING_X_AS_THE_FULL_RELATION_MAP_MOVES_THE_ROUTE_INTO_THE_FUNCTION_AND_CONFUSABILITY_GRAPH__LITERAL_SIDE_INFORMATION_REDUCES_TO_SELF_CUE_LEDGER_WHILE_SEMANTIC_PARAPHRASE_REQUIRES_A_BINDER_SUPPORT_GRAPH_OR_LEARNED_PREDICTIVE_LAW__BIJECTIVE_FULL_GLIM_TOKEN_AND_SHUFFLE_ENCODINGS_HAVE_THE_SAME_IDEAL_CONDITIONAL_ENTROPY_AND_MUTUAL_INFORMATION__ONLY_FINITE_SAMPLE_RESTRICTED_DECODER_DESCRIPTION_OR_CAUSAL_EXECUTION_COST_CAN_DIFFER__NO_NATURAL_HIGH_MASS_CONTROL_BEATING_GLIM_PAIRING_LAW__NO_READY_CANDIDATE`

이다. 코드·학습·CPU/GPU는 실행하지 않는다.

## 10. 다음 비동형 관문

block side-information coding은 pairing과 긴 block를 전제한다. 다음에는 **zero-delay/causal side-information coding**이
online Write/Read와 associative Compose를 제공하는 조건을 감사한다.

```text
질문:
  past source에서 즉시 쓴 finite discrete state와 current raw query side information만으로,
  block buffering·future lookahead 없이 low-distortion answer를 낼 수 있는가?

즉시 반복판정:
  belief/vector state       -> HMM/PSR/RNN
  paired symbol clock       -> supplied alignment
  block syndrome buffer     -> 이번 Cycle의 paired ledger
  query-specific codebook   -> route/program ledger

통과조건:
  causal State/Write/Read와 segment Compose가 닫히고,
  GLIM proper-part가 controls보다 total causal rate-distortion을 줄인다.
```

## 1차 출처

- Slepian & Wolf, *Noiseless Coding of Correlated Information Sources*:
  https://www.mit.edu/~6.454/www_fall_2001/kusuma/slepwolf.pdf
- Wyner & Ziv, *The Rate-Distortion Function for Source Coding with Side Information at the Decoder*:
  https://web.mit.edu/6.962/www/www_fall_2001/kusuma/wynerziv.pdf
- Koulgi et al., *On Zero-Error Source Coding with Decoder Side Information*:
  https://web.ece.ucsb.edu/publications/rose/pubs/pub40-T-IT1-03.pdf
- Orlitsky & Roche, *Coding for Computing*:
  https://doi.org/10.1109/18.915632

## 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE10_CONDITIONAL_NO_GO_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE58_LEFT_INVERSE_BINDING_INFORMATION_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE166_LEARNED_ROUTING_VS_VALUE_CONTENT_CONSERVATION_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE225_LIST_DECODED_GATHER_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE226_RECOMPUTE_OR_STORE_ROUTE_TRILEMMA_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE250_QUERY_SET_CONDITIONAL_LEDGER_CODE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE272_UNIVERSAL_PREDICTION_MEMORY_GROWTH_ENTROPY_INVARIANCE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE290_BOUNDED_BIT_MERGEABLE_SUMMARY_RATE_ERROR_BOUND_2026-08-30.md`
