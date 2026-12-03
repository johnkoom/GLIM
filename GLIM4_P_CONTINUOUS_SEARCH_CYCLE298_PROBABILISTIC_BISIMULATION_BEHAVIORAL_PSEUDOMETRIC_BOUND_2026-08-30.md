# GLIM4-P continuous search — Cycle 298

## 주제

probabilistic bisimulation·behavioral pseudometric이 외부 의미 임베딩이나 positive pair 없이 raw GLIM transition behavior에서 관계 거리를 재귀적으로 생성하는가.

## 성공 원리에서 유도한 가설

Cycle 297의 correlated sampling은 두 predictive law `P,Q`가 이미 가까워야 같은 이산 key를 높은 확률로 만든다. 이번 가설은 그 선행조건을 외부 벡터 대신 transition behavior 자체의 coinductive fixed point로 생성한다.

유한 상태 `S`, 관측 `o(s)`, successor law `P_s`가 주어졌다고 하자. 대표적인 할인형 연산자는 다음처럼 쓸 수 있다.

`F(d)(s,t) = max(d_obs(o(s),o(t)), gamma * W_d(P_s,P_t))`

여기서 `W_d`는 현재 상태 거리 `d`를 운송비로 쓰는 Kantorovich/Wasserstein lifting이다. 반복 fixed point `d*`는 지금 관측뿐 아니라 모든 미래 transition behavior를 재귀적으로 비교한다.

## 새 양성

이 경로는 실제로 외부 Euclidean embedding이나 공급된 유사 pair 없이 transition law만으로 quantitative relation distance를 만든다. `d*(s,t)=0`은 probabilistic bisimulation과 일치하고, 작은 거리는 approximate state aggregation의 근거가 된다. 따라서 Cycle 296의 raw 문자 metric보다 강하고 Cycle 297의 `P,Q closeness`를 내부 dynamics에서 만들 수 있는 진짜 양성이다.

근거:

- Desharnais et al., *Metrics for Labeled Markov Systems* (CONCUR 1999): distance zero와 bisimulation의 일치, quantitative metric, process combinator nonexpansiveness.
- van Breugel & Worrell, *A Behavioural Pseudometric for Probabilistic Transition Systems* (TCS 2005): coalgebraic behavioral pseudometric과 fixed-point 성질.
- Ferns, Panangaden & Precup, *Metrics for Finite Markov Decision Processes* (AAAI 2004): reward difference와 Kantorovich-lifted transition distance의 least fixed point인 bisimulation metric.
- Deng & Du, *Logical, Metric, and Algorithmic Characterisations of Probabilistic Bisimulation* (2011): Kantorovich lifting, monotone functional, zero-distance equivalence, max-flow 기반 알고리즘.

## 근본 구조 감사

### State

문제는 metric이 아니라 입력 state다. 이론은 `S`와 각 `P_s`가 이미 열거되어 있다고 가정한다.

- `s=전체 history/prefix occurrence`: corpus와 함께 상태·transition count 장부가 성장한다.
- `s=고정 suffix/Markov context`: n-gram·CTW·LCC 계열이다.
- `s=학습된 compact state`: HMM·WFA·PSR·CSSR·RNN 또는 기존 predictive quotient 문제다.
- `s=GLIM-C의 240 grammar/59 choice state`: 문자 내부 합법성·직교법 상태이지 장거리 의미 문맥 상태가 아니다.

따라서 state birth는 해결되지 않는다.

### Write

주어진 state ID의 transition count와 관측을 갱신할 수는 있다. 하지만 raw occurrence에서 의미 state/address를 발명하는 Write는 없다. 전체 history를 ID로 삼으면 suffix transition ledger가 된다.

### Read

현재 state와 거리 0 또는 작은 state를 aggregate해 next-law를 읽을 수 있다. 그러나 임의의 과거 relation/value를 current query가 선택 읽기하는 address-value Read는 아니다. nearest-state memory를 추가하면 pairwise search·index·posting ledger가 되돌아온다.

### Compose

두 segment의 raw transition counts는 boundary transition을 포함해 합칠 수 있지만 metric은 전체 transition system에서 다시 fixed point를 풀어야 한다. `B`의 상태와 미래법은 `A`의 incoming state에 의존한다. 논문의 process-combinator nonexpansiveness는 `S(A++B)=Compose(S_A,S_B)`인 sequential segment Compose 증명이 아니다. 이를 닫으려면 incoming state별 transformer, replay, fixed boundary 또는 correction ledger가 필요하다.

### Credit

state와 transition kernel이 주어지면 fixed point는 계산 가능하다. raw next-loss에서 state partition을 배우면 CSSR/causal-state predictive quotient와 suffix count로 환원되고, parametric metric을 학습하면 generic vector/partition learner가 된다.

### LegalOutput

GLIM-C가 합법 bitstream·문자를 강제할 수 있다. 이는 metric의 의미 state birth와 별개다.

## 수학적 환원

sequence history `h1,h2`가 probabilistic bisimilar하다는 것은 immediate output law가 같고 successor equivalence class마다 같은 probability mass를 보내며 이 조건이 재귀적으로 유지된다는 뜻이다. 즉 모든 finite future distribution이 같은 predictive right congruence다.

따라서 zero metric quotient는 Cycle 52/89/114/174의 Hankel predictive quotient·causal state와 동형이다. full canonical GLIM encoding은 문자열의 bijection이므로 이 equivalence와 probability distance를 바꾸지 않는다.

approximate metric은 새 수치량이지만 직접 저장하면 `Theta(|S|^2)` pair distance가 필요하고, 각 update에 successor distribution 간 Kantorovich transport/flow가 든다. 근사 embedding·prototype·learned feature를 쓰면 다시 vector/body가 되고, LSH로 색인하면 Cycle 296~297의 posting trade-off다. 할인 `gamma<1`은 fixed point를 안정화하지만 long-horizon 의미를 약화시키며, `gamma`를 1에 가깝게 하면 반복·민감도·필요 상태가 증가한다.

## GLIM 소유권

full GLIM bit encoding은 bijection이라 predictive equivalence를 보존할 뿐 개선하지 않는다. GLIM grammar state는 orthographic legality만 준다. proper-part/choice-tree 관측을 observation cost에 넣을 수는 있으나 기존 nonlocal matched ownership은 약 `0.01 BPC`로 `0.03 BPC` gate 미달이다.

## 비용·통제 판정

- 외부 의미쌍 없이 재귀 relation distance 생성: **성공**
- raw language state birth: **실패**
- address-value Write/선택 Read: **실패**
- sublinear memory: **실패** — explicit pair metric은 quadratic, quotient도 transition ledger 필요
- segment Compose: **미해결**
- GLIM 고유 소유권: **실패**
- code/training/CPU/GPU gate: **진입 금지**

## 최종 판정

`NEW_PROBABILISTIC_BISIMULATION_BEHAVIORAL_METRIC_BOUND__GIVEN_A_FINITE_LABELED_PROBABILISTIC_TRANSITION_SYSTEM_WITH_ENUMERATED_STATES_AND_TRANSITION_KERNELS_A_KANTOROVICH_LIFTED_FIXED_POINT_CREATES_A_QUANTITATIVE_BEHAVIORAL_DISTANCE_WITHOUT_EXTERNAL_EUCLIDEAN_EMBEDDINGS_AND_ZERO_DISTANCE_CHARACTERIZES_PROBABILISTIC_BISIMULATION__THIS_IS_A_REAL_RECURSIVE_RELATION_DISTANCE_POSITIVE__BUT_FOR_SEQUENCE_HISTORIES_ZERO_DISTANCE_IS_ALL_FUTURE_PREDICTIVE_EQUIVALENCE_AND_THUS_THE_SEALED_CAUSAL_STATE_RIGHT_CONGRUENCE__THE_METHOD_ASSUMES_THE_STATE_SET_AND_TRANSITION_LAWS__FULL_HISTORIES_CREATE_A_SUFFIX_TRANSITION_LEDGER_FIXED_SUFFIXES_REDUCE_TO_NGRAM_CTW_LCC_AND_COMPACT_LEARNED_STATES_REDUCE_TO_HMM_WFA_PSR_CSSR_RNN__DIRECT_METRIC_STORAGE_IS_QUADRATIC_AND_KANTOROVICH_UPDATES_REQUIRE_TRANSPORT_OR_FLOW_WHILE_APPROXIMATION_OR_INDEXING_RETURNS_TO_VECTOR_OR_LSH_POSTINGS__METRIC_STATE_AGGREGATION_DOES_NOT_CREATE_ADDRESS_VALUE_WRITE_OR_QUERY_SELECTIVE_PAST_READ__PROCESS_COMPOSITION_NONEXPANSIVENESS_IS_NOT_SEQUENTIAL_SEGMENT_COMPOSE__FULL_GLIM_BIJECTION_PRESERVES_PREDICTIVE_EQUIVALENCE_AND_COMPILER_STATES_ENCODE_ORTHOGRAPHY_NOT_SEMANTIC_CONTEXT__NO_NEW_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE`

상태는 `NEW_RECURSIVE_BEHAVIOR_DISTANCE_POSITIVE__FINITE_STATE_ORACLE_AND_PREDICTIVE_QUOTIENT_REPEAT__NO_READY_CANDIDATE`다.

## 다음 비동형 방향 — Cycle 299

coinduction up to congruence·proof compression을 감사한다. pairwise `Theta(|S|^2)` relation table 대신 GLIM의 실행·조립 대수가 작은 coinductive rule/certificate로 많은 predictive equivalence를 생성하고 segment Compose까지 보존할 수 있는지 본다.

다음이면 즉시 닫는다.

- automaton/state transition이 공급되면 state birth가 아닌 verification이다.
- congruence가 GLIM syntax에만 걸리면 orthographic equivalence다.
- proof rule을 transition ledger에서 학습하면 program search/support graph다.
- weighted automata equivalence만 계산하면 predictive quotient 반복이다.
