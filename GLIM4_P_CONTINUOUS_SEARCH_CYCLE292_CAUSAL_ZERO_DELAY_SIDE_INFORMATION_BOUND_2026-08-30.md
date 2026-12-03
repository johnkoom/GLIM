# GLIM4-P 연속탐색 Cycle 292 — causal·zero-delay side information 경계

작성일: 2026-08-30  
상태: `NEW_CAUSAL_SIDE_INFORMATION_PENALTY__BINNING_GAIN_DISAPPEARS__COMMON_PART_REDUCTION__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. GOAL 관문

Cycle291의 Slepian-Wolf/Wyner-Ziv 양성은 long paired block와 noncausal decoder side information을 이용한다. 이번에는
GLIM-P가 요구하는 online Write/Read에 가깝게, decoder가 현재까지의 side information만 쓰는 causal 또는 symbol-by-symbol
zero-delay 조건에서도 value-memory 감소가 남는지 감사한다.

```text
활성 GOAL 병목:
  미래 query를 미리 보지 않고 relation을 쓰고, query가 도착한 즉시 올바른 past value를 고르는 causal memory.

후보 직접 메커니즘:
  source X에서 finite message/state W를 즉시 만들고 current query-side Y와 f(W,Y)로 answer를 복원.

직접 측정:
  causal rate-distortion, exact/near-lossless support condition, pairing clock,
  boundary state와 Compose, TRUE/SHUFFLE/TOKEN total cost.
```

## 1. 문헌의 실제 causal 경계

Weissman et al.의 causal side-information 결과에서 decoder의 reconstruction이 side information에 causal하게만 의존하면
rate-distortion은 다음 꼴이다.

```text
R_causal(D) = min I(X;W)
subject to W-X-Y and E[d(X,f(W,Y))] <= D
```

비인과 Wyner-Ziv는 같은 feasible set에서

```text
R_WZ(D) = min [I(X;W) - I(Y;W)]
```

이다. causal restriction에서는 `-I(Y;W)` 항이 사라진다. 즉 long block의 future side information으로 bin index를 풀어내는
binning gain이 더는 가능하지 않다.

이는 중요한 실제 경계다. 특히 near-lossless setting에서 `p(x,y)>0`가 모든 pair에 성립하면 causal side information은
rate를 줄이지 못한다. support graph가 disconnected일 때만 source와 side information 양쪽에서 즉시 계산 가능한 deterministic
common component Z가 남아 rate를 줄일 수 있다.

## 2. GLIM route와 exact common part의 재등장

support bipartite graph의 connected component Z는

```text
Z = f_source(X) = f_query(Y)
```

를 양쪽이 통신 없이 계산하는 최대 deterministic common key다. 이는 Cycle222의 Gács-Körner common route와 같은 객체다.

```text
support disconnected:
  Z별로 source values를 나눠 code 가능. 조건부 양성.

support full/connected:
  near-lossless causal Read에서 Y가 rate를 줄이지 못함.

rare cross-edge:
  exact components가 merge되어 Z가 상수로 붕괴.
```

자연언어의 다의성, 기능어, 표기변형, paraphrase noise는 source/query support를 연결한다. edge threshold를 넣으면 exact common
part가 아니라 approximate block/topic/co-clustering이 되고 Cycle223/HBR 계열로 돌아간다.

## 3. zero-delay 양성의 정확한 범위

zero-delay lossy coding은 scalar quantizer/code와 current aligned side-information symbol을 결합해 distortion을 낮출 수 있다.
고상관 Gaussian sensor pair처럼 `(X_t,Y_t)`가 같은 clock에서 이미 paired되고 joint density와 distortion이 주어지면 실제
양성이다.

그러나 natural language semantic memory와는 입력계약이 다르다.

```text
zero-delay source coding:
  X_t와 Y_t가 동일 time index의 paired measurements.

GLIM semantic memory:
  source occurrence time s와 query time t가 다르고,
  어떤 s가 current t의 pair인지가 미지 relation route.
```

paired clock를 주면 alignment oracle이다. 모든 past s를 scalar code로 남기면 occurrence ledger다. current Y와 각 past code를
scan하면 route 연산이 남는다. scalar quantization은 value compression이며 address birth가 아니다.

## 4. memory source와 causal belief state

source/side information에 temporal memory가 있으면 nonanticipative rate-distortion은 causal reproduction conditional law와
directed-information류 목적을 쓴다. 실제 최적 구현은 known Markov state, posterior/belief, prediction filter 또는
model-specific dynamic program을 유지한다.

```text
finite known Markov source -> finite belief/transition state
Gaussian source            -> continuous vector mean/covariance/filter
unknown broad source       -> growing model/context state
```

이는 causal coding의 실제 양성이지만 GLIM 고유 semantic state를 주지 않는다. belief를 discrete code로 양자화하면 error와
state size tradeoff가 생기고, exact finite state면 HMM/WFA/PSR/predictive quotient다.

## 5. Compose 반례와 조건부 양성

decoder state가 previous reconstructions와 Y-history에 의존한다고 하자. source segment A만의 summary는 A 동안 decoder가 본
Y와 incoming decoder state를 모르면 unique outgoing state를 정할 수 없다.

```text
S_source(A) alone + S_source(B) alone
  != state after causal decode of A++B
```

exact Compose에는 다음 중 하나가 필요하다.

1. paired Y segment와 decoder boundary state를 interface에 포함한다.
2. segment를 모든 possible incoming decoder states에 대한 transition function으로 compile한다.
3. decoder state가 source-only finite congruence라 Y에 독립이다.

1은 paired side-information ledger, 2는 transition table/BDD/program이며 state 수와 함께 커지고, 3은 finite predictive
automaton으로 환원된다. GLIM-C의 orthographic state transformer는 2의 작은 실제 예지만 semantic decoder state는 아니다.

## 6. State/Write/Compose/Read/Credit/LegalOutput

```text
State:
  GLIM-C + causal source code W + decoder/common state + paired clock/route residual.

Write(address,value):
  current aligned X_t에는 scalar/finite code를 즉시 쓸 수 있음.
  later semantic query의 address는 모름.

Compose(S_A,S_B):
  paired Y boundary와 decoder state가 있으면 causal replay 가능.
  source-only arbitrary segment Compose는 닫히지 않음.

Read(query,state):
  aligned Y_t와 W_t면 f(W_t,Y_t)를 즉시 decode.
  unaligned past occurrence 선택에는 common key/index/scan이 필요.

Credit:
  known paired distortion은 encoder/decoder cells에 도달.
  raw next-loss에서 source-query pair를 찾는 credit route는 없음.

LegalOutput:
  decoded vote를 GLIM-C legal branch distribution으로 normalize 가능.
```

## 7. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  current query cue와 correlated residual을 결합하면 value memory를 줄일 수 있다.

검증된 성공원리 B:
  causal state는 future를 보지 않고 evidence와 decoder boundary를 보존해야 한다.

사용하는 GLIM 근본 구조:
  legal choice event의 symbol-by-symbol code와 orthographic state transformer.

형식 계약:
  causality를 걸면 noncausal binning gain이 사라지며 near-lossless benefit은 deterministic common part에 제한된다.

공학 경로:
  scalar code는 low latency지만 codebook, paired alignment, decoder state, scan/index를 포함해야 함.

generic 부분:
  causal source coding, scalar quantization, nonanticipative RDF, belief filtering.

GLIM 고유분:
  source/query 양쪽에서 즉시 계산되는 high-mass canonical common key와 restricted decoder cost.

미확인:
  natural nonlocal semantics에서 GLIM proper-part support가 controls보다 덜 connected다.
```

## 8. 과거 실패 환원

```text
deterministic causal common part   -> Cycle222 Gács-Körner route
noisy approximate common key      -> Cycle223 NICD/HBR
aligned scalar side information   -> supplied pairing/clock
finite causal belief              -> HMM/WFA/PSR/predictive quotient
continuous belief/filter          -> generic vector RNN/SSM/Kalman
per-occurrence instant code       -> value ledger
all-past current scan             -> Cycle226 adaptive/list route
```

이번 Cycle의 새 진전은 GLIM online 조건에서는 Slepian-Wolf식 binning 이득이 유지되지 않고, near-lossless causal benefit이
이미 감사한 deterministic common route로 정확히 축소된다는 것이다.

## 9. 판정

```text
맞음:
  causal/zero-delay side information은 aligned lossy source coding에서 distortion을 줄일 수 있다.
  exact disconnected support가 있으면 양쪽이 즉시 계산하는 common component로 rate를 줄일 수 있다.

틀림:
  noncausal Slepian-Wolf binning 이득이 online GLIM Write/Read에도 그대로 남는다.
  scalar zero-delay code가 unaligned semantic source-query route를 만든다.
  GLIM-C character state가 semantic common component다.

미확인:
  raw natural source/query GLIM observables에 robust high-mass deterministic common component가 있다.
```

최종 판정은

`NEW_CAUSAL_ZERO_DELAY_SIDE_INFORMATION_BOUND__WITH_RECONSTRUCTION_RESTRICTED_TO_CAUSAL_DECODER_SIDE_INFORMATION_THE_WYNER_ZIV_SUBTRACTED_MUTUAL_INFORMATION_TERM_DISAPPEARS_AND_NONCAUSAL_BINNING_GAIN_IS_UNAVAILABLE__IN_THE_NEAR_LOSSLESS_FINITE_ALPHABET_CASE_FULL_POSITIVE_X_Y_SUPPORT_MAKES_CAUSAL_SIDE_INFORMATION_RATE_USELESS_WHILE_DISCONNECTED_SUPPORT_LEAVES_ONLY_A_DETERMINISTIC_COMMON_COMPONENT_COMPUTABLE_FROM_EITHER_SIDE__THIS_IS_THE_GACS_KORNER_COMMON_ROUTE_ALREADY_AUDITED__ZERO_DELAY_SCALAR_CODING_CAN_EXPLOIT_CORRELATION_FOR_PREALIGNED_LOSSY_SENSOR_PAIRS_BUT_DOES_NOT_IDENTIFY_WHICH_PAST_LANGUAGE_OCCURRENCE_A_CURRENT_QUERY_ADDRESSES__SOURCES_WITH_MEMORY_REQUIRE_A_KNOWN_MARKOV_BELIEF_FILTER_OR_GROWING_CONTEXT_STATE__SOURCE_ONLY_SEGMENT_COMPOSE_FAILS_UNLESS_PAIRED_SIDE_INFORMATION_AND_DECODER_BOUNDARY_STATE_OR_A_FULL_STATE_TRANSFORMER_ARE_CARRIED__RAW_GLIM_C_SUPPLIES_ONLY_ORTHOGRAPHIC_CAUSAL_CONTROL__NO_ROBUST_HIGH_MASS_CONTROL_BEATING_SEMANTIC_COMMON_COMPONENT__NO_READY_CANDIDATE`

이다. 코드·학습·CPU/GPU는 실행하지 않는다.

## 10. 다음 비동형 관문

causal은 future side information을 전혀 못 보고 noncausal block은 전부 본다. 다음에는 **유한 lookahead/delay**가 두 극단
사이에서 semantic pairing을 작은 buffer로 만들 수 있는지 감사한다.

```text
질문:
  d-step future query cue만 미리 보면 source write를 올바른 relation block에 배치할 수 있는가?

통과조건:
  fixed d와 bounded buffer로 arbitrary segment Compose가 닫힘.
  relation span tail을 버린 regret와 covered mass를 명시.
  paired clock나 supplied span을 쓰지 않음.
  TRUE가 matched TOKEN/SHUFFLE보다 작은 delay-rate-distortion을 보임.

즉시 폐쇄:
  d가 relation span과 함께 성장 -> growing lookahead ledger.
  fixed d가 local relation만 포착 -> local n-gram/cache.
  boundary span map을 저장       -> endpoint ledger.
```

## 1차 출처

- Weissman et al., *Source Coding with Causal Side Information at the Decoder*:
  https://web.stanford.edu/~tsachy/pdf_files/Source%20Coding%20with%20Causal%20Side%20Information%20at%20the%20Decoder.pdf
- Neuhoff & Gilbert, *Causal Source Codes*:
  https://doi.org/10.1109/TIT.1982.1056552
- Chen & Tuncel, *Low-Delay Prediction- and Transform-Based Wyner-Ziv Coding*:
  https://intra.ece.ucr.edu/~ertem/Publications_files/sp2011_02.pdf
- Stavrou et al., *Information Nonanticipative Rate Distortion Function and Its Applications*:
  https://arxiv.org/abs/1405.1593

## 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE16_PREDICTIVE_RATE_DISTORTION_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE174_EXACT_ONLINE_ERASURE_EQUIVALENCE_AND_APPROXIMATE_RETENTION_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE222_GACS_KORNER_COMMON_ROUTE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE223_NOISY_COMMON_KEY_DISTILLATION_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE225_LIST_DECODED_GATHER_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE226_RECOMPUTE_OR_STORE_ROUTE_TRILEMMA_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE291_DECODER_SIDE_INFORMATION_PAIRING_ROUTE_BOUND_2026-08-30.md`
