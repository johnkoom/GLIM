# GLIM4-P 연속탐색 Cycle 293 — finite lookahead·delay·relation span 경계

작성일: 2026-08-30  
상태: `NEW_FINITE_LOOKAHEAD_CONDITIONAL_POSITIVE__FIXED_D_LOCAL_PAIRING_ONLY__UNBOUNDED_SPAN_AND_BOUNDARY_LEDGER__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. GOAL 관문

Cycle292는 causal decoder side information에서 noncausal binning gain이 사라짐을 확인했다. 이번에는 source write 뒤
`d`개 future query cue를 기다리는 유한 lookahead 또는 고정 지연이 bounded buffer만으로 semantic pairing을 만드는지 감사한다.

```text
활성 GOAL 병목:
  source occurrence s와 later query t 사이의 unknown relation route를 작은 bit state로 보존.

후보 직접 메커니즘:
  source write를 d symbol만 보류하고 Y_{s:s+d}에서 query cue를 찾아 relation slot에 배치.

직접 측정:
  relation span L=t-s, covered mass P(L<=d), buffer/delay bits,
  segment boundary interface, long-span miss/exception cost, matched controls의 total BPC.
```

## 1. 문헌의 실제 finite-lookahead 경계

El Gamal·Weissman은 i번째 reconstruction이 encoder의 global index T와 side information `Y^{i+d}`만 보는 문제를 분석했다.
`d=0`은 causal, `d>0`은 fixed-lag smoothing이며, finite d에는 computable infinite-letter rate-distortion expression이 있다.
따라서 일부 lossy correlated source에서 finite lookahead가 causal보다 나아질 수 있다는 조건부 양성은 실제다.

하지만 near-lossless finite-alphabet source에서 joint support가 full positive이면 **모든 고정 finite d에서 side information이
쓸모없다**. 비제약 Slepian-Wolf rate에 접근하려면 lookahead가 block length와 함께 자라야 한다. 논문은 임의
`R in (H(X|Y),H(X))`에 대해 `d_n=C(R)log n` 성장을, `H(X|Y)` 자체에는 super-logarithmic 성장을 제시한다.

더 중요한 입력계약 차이가 있다. 이 결과의 encoder index `T=T(X^n)`는 source block 전체를 볼 수 있다. active GLIM의
online Write보다 느슨하다. encoder까지 causal하고 zero-delay instantaneous code를 요구하면 Kaspi·Merhav의 single-user
결과에서는 optimal code가 scalar side-information-aware pair의 time sharing이며, future side-information lookahead도
성능을 개선하지 않는다.

## 2. relation span으로 옮긴 경계

past source가 s에 쓰이고 그 source를 지정하는 query cue가 t에 도착하면 span을 `L=t-s`라 하자.

```text
L <= d and cue unique:
  d-buffer 안에서 source-query pairing 가능. 실제 조건부 양성.

L > d:
  write 시점에는 cue가 아직 없으므로 route를 만들 수 없음.
  source를 spill ledger에 남기거나 버리거나 future history를 재탐색해야 함.

여러 source가 같은 d-window에 존재:
  distance만으로는 부족하고 key/index/list selector가 필요.
```

따라서 fixed d는 bounded-span relation만 다룬다. 가장 가까운 source, 최근 occurrence, d-window feature는 local cache,
gapped n-gram, fixed-order context의 다른 표현이다. natural language relation span에 긴 tail이 있으면 coverage를 높이기 위해
d, delay, buffer 또는 exception ledger가 함께 자란다.

## 3. Compose 경계

segment A 끝의 source가 segment B 시작 `d` 위치 안의 query와 pair가 될 수 있다. A와 B를 따로 summarize한 뒤 정확히
Compose하려면 최소한 다음 interface가 필요하다.

```text
suffix_d(A): 아직 query가 도착하지 않은 마지막 d source/cue state
prefix_d(B): A의 source를 닫을 수 있는 첫 d query-side state
spill(A/B): span>d인 live relation endpoint 또는 exception
```

fixed d와 bounded local relation만 허용하면 prefix/suffix O(d)로 associative Compose를 만들 수 있다. 이것은 실제 공학적
양성이다. 하지만 arbitrary long relation까지 exact하게 보존하면 spill endpoint 수가 history와 함께 자란다. d를 n 또는
max relation span과 함께 키워도 boundary state와 delay가 함께 커진다.

## 4. GLIM 근본 구조가 주는 것과 못 주는 것

GLIM-C의 prefix-free legal choice와 canonical character-bit execution은 bit/character boundary를 직접 찾고, proper-part 상태를
작은 orthographic interface로 합성하는 데 유효하다. literal repetition, morphology, 짧은 문법 의존처럼 query cue가 raw
proper-part와 국소적으로 결합하면 finite-sample decoder를 줄일 가능성도 있다.

그러나 이 구조만으로는 다음을 정하지 않는다.

```text
어느 past occurrence가 current query의 source인가
그 relation의 span이 얼마인가
paraphrase가 어느 literal/canonical key와 대응하는가
동일 window의 여러 후보 중 무엇을 선택하는가
```

full canonical GLIM과 matched TOKEN/SHUFFLE이 가역이면 ideal rate-distortion 자체는 바뀌지 않는다. GLIM 고유 이득은
restricted causal decoder에서 local proper-part가 같은 d와 memory로 controls보다 더 많은 자연 nonlocal relation mass를
포착할 때만 성립한다. 현재 그런 고질량 법칙은 없다.

## 5. State/Write/Compose/Read/Credit/LegalOutput

```text
State:
  GLIM-C legal state + d-step pending buffer + cue selector + span>d spill residual.

Write(address,value):
  source를 d symbol 보류하고 cue가 unique하게 도착하면 local slot을 닫음.
  cue 미도착·collision이면 spill/list/exception 필요.

Compose(S_A,S_B):
  suffix_d(A)와 prefix_d(B)를 cross-match하고 spill을 합침.
  spill을 버리면 long relation은 보존되지 않음.

Read(query,state):
  d 안의 unique cue는 즉시 Read 가능.
  여러 후보나 span>d에는 key/index/scan이 필요.

Credit:
  d-window 안의 matched pair에는 loss를 귀속 가능.
  delayed long-tail pair에는 endpoint credit route가 별도로 필요.

LegalOutput:
  local/spill vote를 GLIM-C legal branch distribution으로 normalize.
```

## 6. 성공원리·형식·공학 카드

```text
검증된 성공원리 A:
  future cue가 bounded delay 안에 도착하면 pending state를 닫아 write ambiguity를 줄일 수 있다.

검증된 성공원리 B:
  exact segment composition은 boundary에서 아직 닫히지 않은 dependency를 interface에 보존해야 한다.

사용하는 GLIM 근본 구조:
  character-to-bit direct code, legal choice boundary, proper-part executable state.

형식 계약:
  fixed d는 d-local dependency만 닫고 full-support near-lossless source에는 side-information rate gain이 없다.

공학 경로:
  ring buffer O(d), prefix/suffix boundary O(d), collision list, long-span spill counter.

generic 부분:
  fixed-lag smoothing, limited-lookahead source coding, delayed cache/gapped context.

GLIM 고유분:
  동일 budget에서 raw proper-part가 controls보다 더 낮은 local pairing description cost를 갖는가.

미확인:
  그 차이가 natural nonlocal prediction mass >=5%에서 유지되는가.
```

## 7. 과거 실패 환원과 matched gate

```text
fixed d nearest/recent selector -> local n-gram/cache
d-window all-candidate scan     -> list route
growing d                       -> growing buffer and delay
span>d endpoint spill           -> relation ledger
semantic cue similarity         -> vector/binder/support graph
literal canonical cue           -> LCC/self-cue route
```

실험 후보가 생기려면 TRUE/SHUFFLE/TOKEN에 같은 d, ring-buffer bytes, delay, cue features, list cap, spill budget을 준다.
통과조건은 같은 BPC에서 natural nonlocal mass `>=5%`, TRUE advantage `>=0.03 BPC`, long-span miss 또는 exception cost를 포함한
total cost 개선이다. 현재는 이 조건을 예측할 GLIM 고유 법칙이 없어 코드·학습으로 승격하지 않는다.

## 8. 판정

```text
맞음:
  finite lookahead는 일부 lossy paired source에서 causal보다 나을 수 있다.
  bounded-span unique cue 관계는 O(d) pending buffer와 boundary로 Compose할 수 있다.

틀림:
  arbitrary semantic relation도 fixed d와 fixed state로 닫힌다.
  decoder lookahead 정리 자체가 online source Write를 제공한다.
  GLIM-C의 orthographic boundary가 relation span과 source-query pairing을 정한다.

미확인:
  raw GLIM proper-part가 matched controls보다 자연 고질량 관계의 span 또는 pairing cost를 줄인다.
```

최종 판정은

`NEW_FINITE_LOOKAHEAD_DELAY_BOUND__LIMITED_DECODER_SIDE_INFORMATION_LOOKAHEAD_INTERPOLATES_BETWEEN_CAUSAL_AND_NONCAUSAL_RATE_DISTORTION_AND_CAN_HELP_SOME_LOSSY_CORRELATED_SOURCES__BUT_FOR_NEAR_LOSSLESS_FINITE_ALPHABET_SOURCES_WITH_FULL_POSITIVE_SUPPORT_ANY_FIXED_LOOKAHEAD_D_LEAVES_SIDE_INFORMATION_USELESS__WITH_A_CAUSAL_ZERO_DELAY_ENCODER_EVEN_FUTURE_SIDE_INFORMATION_LOOKAHEAD_DOES_NOT_IMPROVE_THE_OPTIMAL_SCALAR_SIDE_INFORMATION_AWARE_CODE__A_D_STEP_BUFFER_CAN_ROUTE_ONLY_RELATIONS_WHOSE_QUERY_CUE_ARRIVES_WITHIN_D_AND_IS_UNIQUE__FIXED_D_THEREFORE_REDUCES_TO_LOCAL_WINDOW_OR_GAPPED_CONTEXT_MEMORY_WHILE_D_GROWING_WITH_RELATION_SPAN_REQUIRES_GROWING_BUFFER_DELAY_AND_BOUNDARY_STATE__EXACT_SEGMENT_COMPOSE_RETAINS_D_SYMBOL_SUFFIX_PREFIX_INTERFACES_AND_ANY_LONGER_LIVE_ENDPOINT_LEDGER__GLIM_C_SUPPLIES_ORTHOGRAPHIC_BOUNDARIES_NOT_SEMANTIC_SPAN_OR_PAIRING__NO_CONTROL_BEATING_HIGH_MASS_GLIM_SPECIFIC_DELAY_RATE_DISTORTION_LAW__NO_READY_CANDIDATE`

이다. 코드·학습·CPU/GPU는 실행하지 않는다.

## 9. 다음 비동형 관문

다음에는 **synchronization string·edit-channel document exchange**가 explicit occurrence index 없이 delayed noisy repetition을
align하는지 감사한다. GLIM legal code의 prefix-free/self-synchronizing 성질이 literal insertion/deletion corruption에는 실제
route를 줄 수 있는지, 그리고 그것이 semantic paraphrase까지 확장되는지 분리한다.

```text
통과조건:
  supplied shared position tag 없이 raw GLIM legal structure에서 sync markers가 생성됨.
  insertion/deletion 이후 source-query alignment state가 sublinear임.
  semantic relation에도 literal edit-channel 이상으로 natural high-mass coverage가 있음.

즉시 폐쇄:
  external synchronization symbols -> supplied index.
  literal repetition만 처리        -> self-cue/LCC.
  paraphrase matcher 필요           -> binder/vector/support graph.
```

## 1차 출처

- Abbas El Gamal & Tsachy Weissman, *Source Coding with Limited Side Information Lookahead at the Decoder*:
  https://web.stanford.edu/~tsachy/source_coding_w_limited_side_info.pdf
- Yonatan Kaspi & Neri Merhav, *Zero-Delay and Causal Single-User and Multi-User Lossy Source Coding with Decoder Side Information*:
  https://arxiv.org/abs/1301.0079

## 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE222_GACS_KORNER_COMMON_ROUTE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE225_LIST_DECODED_GATHER_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE226_RECOMPUTE_OR_STORE_ROUTE_TRILEMMA_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE281_SESSION_WIDTH_LAST_OCCURRENCE_INDEX_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE292_CAUSAL_ZERO_DELAY_SIDE_INFORMATION_BOUND_2026-08-30.md`
