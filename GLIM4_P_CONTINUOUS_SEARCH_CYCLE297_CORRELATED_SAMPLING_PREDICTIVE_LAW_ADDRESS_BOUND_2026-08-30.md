# GLIM4-P 연속탐색 Cycle 297 — correlated sampling·predictive-law address 경계

작성일: 2026-08-30  
상태: `NEW_PREDICTIVE_DISTRIBUTION_HASH_POSITIVE__TV_GEOMETRY_AND_PREDICTIVE_STATE_PRECONDITION__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. GOAL·사용자 지시 잠금

```text
목표:
  GLIM 문자-비트 직접 실행과 합법 조립이 사라지지 않으면서,
  동적 의미·문맥 관계를 학습·보존·선택 읽는 일반 예측 알고리즘 후보를 찾는다.

반드시 지킬 것:
  State/Write/Compose/Read/Credit/LegalOutput,
  TRUE/SHUFFLE/TOKEN 귀속, 자연 적용질량, total state·실측 공학비용.

하면 안 되는 것:
  고정 GLIM 거리를 의미로 승격, predictive quotient·hash table 재포장,
  외부 embedding/teacher 사용, gate 없는 코드·학습·GPU 실행.

이번에 허가된 범위:
  새 문헌·수학적 반례·자연자료 구조증거의 이론 감사.
```

Cycle296의 LSH는 per-record helper 없이 approximate bucket을 만들었지만 prespecified point metric을 요구했다. 이번에는 source와
query가 각각 discrete predictive law `P,Q`만 알고 shared public randomness로 같은 sample/key를 뽑아 raw point metric을
제거할 수 있는지 본다.

```text
GOAL 병목:
  source와 later query가 같은 semantic relation address를 독립 생성해야 함.

후보 직접 메커니즘:
  K(P;R), K(Q;R)를 shared public random tape R로 계산해 relation bucket key로 사용.

직접 측정:
  dTV(P,Q), agreement/disagreement, key entropy, far collision,
  predictive-law representation bits, bucket/posting bytes, Compose residual,
  TRUE/SHUFFLE/TOKEN conditional BPC와 같은 장치 비용.
```

## 1. 문헌의 실제 양성

finite universe `Omega` 위 두 distribution `P,Q`와 shared randomness `R`가 있을 때 correlated sampling은 communication 없이
각 marginal을 정확히 보존하면서 두 output을 높은 확률로 같게 만들 수 있다.

```text
X = f(P,R) ~ P
Y = g(Q,R) ~ Q
delta = dTV(P,Q) = (1/2) sum_w |P(w)-Q(w)|

Pr[X != Y] <= 2 delta / (1+delta)
Pr[X  = Y] >= (1-delta) / (1+delta) >= 1-2delta
```

Kleinberg-Tardos·Holenstein의 보편 construction은 shared random sequence `(omega_i,r_i)`를 `Omega x [0,1]`에서 뽑고 각 side가
자기 probability graph 아래에 처음 들어오는 `omega_i`를 선택한다. 따라서 source와 query는 서로의 distribution이나
per-record helper를 보지 않고도 합의한다.

Bavarian et al.의 하한은 large finite universe의 보편 전략에서 이 `2delta/(1+delta)` disagreement가 본질적으로 최적임을
보인다. 둘을 함께 아는 centralized maximal coupling의 최소 disagreement `delta`와 달리, 각 side가 자기 distribution만 보는
noninteractive universal strategy는 worst case에서 약 두 배를 피할 수 없다.

즉 다음은 **맞다**.

```text
이미 가까운 두 predictive law가 있으면
vector similarity search나 per-item helper 없이
shared public randomness만으로 approximate common discrete key를 만들 수 있다.
```

## 2. 새 형식 결과: probability simplex 위의 LSH

correlated sampler가 만드는 `(X,Y)`도 P,Q의 coupling이다. 모든 coupling의 agreement는 common mass를 넘지 못한다.

```text
Pr[X=Y] <= sum_w min(P(w),Q(w)) = 1-dTV(P,Q)
```

따라서 TV-near/far threshold `r<R`에 대해 다음 두 경계를 동시에 얻는다.

```text
dTV(P,Q) <= r:
  collision >= p1 = (1-r)/(1+r)

dTV(P,Q) >= R:
  collision <= p2 = 1-R
```

`p1>p2`가 되려면

```text
R > 2r/(1+r)
```

이면 충분하다. 즉 correlated sampling은 raw string point가 아니라 **predictive distribution simplex의 TV distance**를 위한
helper-free randomized hash family로 해석할 수 있다. 이것이 Cycle296과 구별되는 실제 새 양성이다.

그러나 metric이 사라진 것은 아니다. raw Hamming/edit metric이 `dTV(P,Q)`로 옮겨졌다. 의미상 related source/query가 close
predictive laws를 만든다는 전제가 핵심이다.

## 3. amplification과 주소용량

k개의 independent shared tapes에서 나온 sample tuple을 한 key로 쓰면 near/far collision은 독립적으로 거듭제곱된다.

```text
K_k(P) = (K(P;R_1),...,K(P;R_k))

near collision >= [(1-r)/(1+r)]^k
far collision  <= (1-R)^k
```

k를 늘리면 discrimination은 좋아지지만 near recall도 함께 줄어든다. L개 independent table로 recall을 복구하면 Cycle296의
multi-table posting trade-off가 그대로 돌아온다.

single sample의 key entropy도 `H(P)`를 넘지 않는다. `Omega={0,1}`인 next-bit distribution에서는 key가 겨우 1 bit다.
많은 context가 같은 key로 합쳐지므로 multiple samples, multiple choice depths, posting rerank 또는 bucket histogram이 필요하다.
`Omega`를 full legal character나 continuation으로 키우면 key capacity는 늘지만 distribution 계산·표현비용도 커진다.

## 4. 가장 강한 GLIM-native 종이 구성: GPCS

가능한 가장 강한 구성은 `GPCS = GLIM Predictive Correlated Sampler`다.

```text
1. current GLIM causal state에서 legal next-character predictive law P_t를 계산.
2. fixed public random tapes R_1:k로 K_t=K_k(P_t)를 계산.
3. observed relation value를 bucket K_t에 Write.
4. later query law Q_u에서 같은 K_u를 계산해 bucket value를 Read.
5. retrieved counts를 GLIM-C legal joint output에 혼합.
```

이는 정적 GLIM bit 거리 대신 **말뭉치에서 학습된 동적 conditional law**를 주소로 쓴다는 점에서 성공원리와 맞는다. address와
value도 분리된다. 따라서 이름만 보고 F1 static-geometry 실패로 닫으면 안 된다.

하지만 아래 세 필요조건에서 막힌다.

## 5. 첫째 경계: P,Q가 이미 의미를 담아야 한다

correlated sampler는 distribution을 학습하거나 related pair를 발견하지 않는다. 입력된 P,Q가 close할 때만 합의한다.

```text
P,Q가 one-step next law:
  같은 현재 marginal을 가진 서로 다른 hidden relation law를 구별하지 못함.
  Cycle278 SAME/FLIP 반례처럼 같은 one-step law 뒤 같은 observation을 봐도 future가 달라질 수 있음.

P,Q가 all-future law:
  exact causal-state/predictive-equivalence object가 먼저 필요.

P,Q가 empirical continuation table:
  context/future count ledger와 smoothing이 필요.

P,Q가 learned compact state의 output:
  HMM/WFA/PSR/RNN/SSM 또는 generic predictor가 의미학습 본체.
```

따라서 sampler는 `predictive law -> approximate address` compiler다. 아직 없는 `raw occurrence -> reusable predictive law`를
만들지 않는다. 좋은 P,Q를 만들었다면 가장 어려운 semantic State/Credit 문제가 이미 앞단에서 풀린 것이다.

## 6. 둘째 경계: full GLIM code는 TV geometry를 바꾸지 않는다

canonical GLIM encoding `phi:Sigma->C`가 legal codeword와 character 사이의 bijection이면 distribution pushforward에 대해

```text
dTV(P,Q) = dTV(phi_*P, phi_*Q)
```

다. common mass와 maximal possible agreement도 같다. full legal character distribution을 GLIM codeword distribution으로
바꾸는 것은 outcome 이름을 바꾸는 것뿐이다.

GLIM prefix tree에서 shared uniforms로 branch를 함께 타면 dense flat enumeration 없이 legal sample을 만들 수 있다. 그러나
그것은 특정 tree-dependent coupling이며 full leaf agreement는 여전히 `1-dTV(P,Q)`를 넘지 못한다. canonical tree가
semantic information을 새로 만들지는 않는다.

proper-part나 early prefix에서 key를 멈추면 TRUE tree assignment가 영향을 줄 수 있다. 대신 다른 characters를 같은
coarse bucket에 합치므로 lexical residual·polysemy collision이 생긴다. 이 고유분의 현재 자연 근거는 QOR output ownership
약 `+0.00487 BPC`와 canonical fragment 약 `0.01 BPC` 수준으로 `0.03 BPC` gate보다 작다.

즉 full law는 TOKEN-invariant이고, partial law만 GLIM-specific일 수 있지만 확인된 효과가 너무 작다.

## 7. 셋째 경계: universal sampler와 ledger의 공학비용

Kleinberg-Tardos·Holenstein의 표준 finite-universe construction에서 한 proposal의 acceptance probability는

```text
(1/|Omega|) sum_w P(w) = 1/|Omega|
```

이므로 sample 하나당 expected proposal 수는 `|Omega|`다. full GLIM legal alphabet이면 대략 11K outcome 규모다. 이것은
모든 correlated sampler의 보편 하한은 아니다. alias/structured sampler, weighted sampling, tree traversal은 다른
trade-off를 갖는다. 다만 context마다 바뀌는 P를 exact consistent sample로 만들 때 probability evaluation·support 탐색비가
무료가 아님을 보인다.

key 뒤의 value 상태도 그대로 남는다.

```text
K -> all records:
  selective rerank 가능, posting ledger 성장.

K -> value histogram:
  parameter는 작지만 occupied-key count가 data와 함께 성장하고 instance ownership을 섞음.

fixed K budget:
  collision/load 증가, open-world relation point Read 손실.
```

따라서 GPCS는 predictive-law similarity index이며 장부를 제거하지 않는다.

## 8. Compose·Credit 반례

segment A와 B의 bucket histograms는 key별 addition으로 associative하게 합칠 수 있다.

```text
Compose_bucket(S_A,S_B)[K,v] = S_A[K,v] + S_B[K,v]
```

그러나 B 초반의 predictive law는 A의 causal state에 의존한다. segment B를 독립 실행해 만든 keys는 `A++B`에서 실제로
나오는 keys와 다를 수 있다.

```text
K(P_t(B alone)) != K(P_t(A++B))
```

exact Compose에는 다음 중 하나가 필요하다.

```text
B의 모든 possible incoming predictive states에 대한 transformer,
A의 terminal state로 B를 replay,
fixed-order suffix/prefix boundary,
context별 key correction ledger.
```

이는 Cycle52/89/226의 predictive-state·store-or-recompute 경계다.

Credit도 분리해야 한다. next-choice NLL은 P_t를 좋은 marginal predictor로 학습할 수 있지만, relation retrieval에 필요한
source-query collision과 far separation을 직접 credit하지 않는다. collision loss를 추가하면 positive pair 또는
retrieval target이 필요하고, 그 pair birth가 원래 binder 문제다. hard random bucket에는 별도 score-function/program search
비용도 생긴다.

## 9. State/Write/Compose/Read/Credit/LegalOutput

```text
State:
  GLIM-C + predictive-law generator G + public random tapes/seeds
  + K-to-value postings/histograms + collision/provenance residual.

Write(address,value):
  P_t=G(history)를 K(P_t;R)로 변환해 value와 분리 저장 가능.
  semantic content는 G가 이미 P_t에 넣어야 함.

Compose(S_A,S_B):
  fixed keys의 count addition은 associative.
  B keys가 incoming A state에 의존해 independent segment composition은 닫히지 않음.

Read(query,state):
  Q_t에서 per-record helper 없이 같은 approximate key 계산 가능.
  recall/selectivity는 TV separation, k,L,posting rerank에 의존.

Credit:
  P_t marginal NLL은 generic predictor credit.
  relation collision credit는 paired target/binder 없이는 정의되지 않음.

LegalOutput:
  retrieved value counts를 GLIM-C legal branch/character joint distribution으로 exact normalize 가능.
```

## 10. 성공원리·근본·형식·공학 카드

```text
검증된 성공 원리 A:
  고정 GLIM geometry가 아니라 corpus conditional relation에서 address를 만들어야 한다.

검증된 성공 원리 B:
  address와 value를 분리하고 current query가 같은 address를 재생성해야 한다.

검증된 성공 원리 C:
  public randomness는 per-record helper 없이 두 local law를 discrete key로 결속할 수 있다.

사용하는 GLIM 근본 구조:
  character-to-bit direct execution, prefix-free legal trie, choice branch probabilities,
  full legal outcome을 dense embedding으로 바꾸지 않는 executable sampling.

형식 계약:
  exact marginals P,Q, TV agreement bound, legal probability mass 1,
  segment incoming-state dependence와 bucket collision을 state에 포함.

공학 경로:
  bitwise legal-tree sampler는 dense embedding을 피할 가능성이 있으나
  probability evaluations, samples, keys, occupied buckets, postings, allocator와 random probes를 전부 실측.

generic 부분:
  correlated sampling, coupling, TV distance, LSH amplification, predictive distribution model.

GLIM 고유분:
  canonical choice-tree/proper-part coarsening이 같은 predictive-law accuracy에서
  TOKEN/SHUFFLE보다 적은 sample/key/state로 nonlocal relation collision gap을 만드는 부분만 인정.

미확인:
  natural high-mass source/query가 GLIM-owned compact P,Q를 만들고
  canonical tree가 controls보다 >=0.03 BPC의 conditional retrieval 이득을 준다는 주장.
```

## 11. 과거 실패 환원과 사전 gate

```text
full-character P,Q                    -> TOKEN-bijective predictive distribution
all-future P,Q                        -> causal state/predictive quotient
empirical continuation P,Q            -> context/future count ledger
compact learned P,Q                   -> generic RNN/SSM/PSR vector/state
K(P;R)                                -> distribution-space LSH
K-to-value map                         -> hash/posting ledger
partial GLIM tree law                 -> output-role/fragment coarse bucket
retrieval collision objective         -> paired binder/partition learner
segment key correction                -> replay/transformer/residual ledger
```

따라서 GPCS는 비트 native postprocessor로는 명시 가능하지만 새 predictive-state 불변량이 아니다. code 전 gate는 다음이다.

```text
1. external model 없이 raw GLIM에서 P_t,Q_t를 만드는 exact causal law 명시.
2. one-step marginal이 아닌 recursive relation distinction 반례 통과.
3. near/far TV gap과 K collision gap을 natural held-out에서 사전 측정.
4. TRUE - max(SHUFFLE,TOKEN) conditional gain >=0.03 BPC.
5. nonlocal affected mass >=5%, local/exact-cache 위 residual >=0.03 BPC.
6. predictive-law generator + seeds + keys + postings + exceptions total bits가 controls보다 작음.
7. independent segment Compose 또는 replay/correction total cost 명시.
```

현재 1,2,4,7이 충족되지 않는다. 코드·CPU·GPU 후보로 올리지 않는다.

## 12. 최종 판정

```text
STATUS:
NEW_PREDICTIVE_DISTRIBUTION_HASH_POSITIVE__TV_GEOMETRY_AND_PREDICTIVE_STATE_PRECONDITION__NO_READY_CANDIDATE

맞음:
  close P,Q가 이미 있으면 shared randomness만으로 helper-free approximate common key를 만들 수 있다.
  이 construction은 TV probability simplex 위의 randomized LSH로 형식화할 수 있다.

틀림:
  correlated sampling이 semantic predictive law를 학습한다.
  full GLIM encoding이 TV geometry나 가능한 agreement를 개선한다.
  sample key만으로 posting ledger와 segment-state dependence가 사라진다.

미확인:
  canonical GLIM choice tree가 controls보다 작은 predictive-law key와 큰 natural conditional gain을 만든다.

READY_FOR_APPROVAL = NO
```

새 증거는 얻었다. fuzzy extractor의 per-record helper는 제거할 수 있고, raw point metric도 predictive-law TV geometry로
대체할 수 있다. 그러나 이것은 의미 상태의 탄생이 아니라 **이미 존재하는 의미 상태를 확률적 주소로 컴파일**하는 법이다.

## 13. 다음 비동형 탐색

다음 Cycle298에서는 **probabilistic bisimulation·behavioral pseudometric**을 감사한다. correlated sampling이 전제로 둔 P,Q
closeness를 외부 embedding이나 supplied pair 없이, raw GLIM transition behavior의 recursive coupling fixed point로 만들 수
있는지 본다.

```text
통과 가능성:
  transition behavior에서 relation distance가 재귀적으로 자생하고,
  GLIM legal choice structure가 TOKEN/SHUFFLE보다 작은 exact/approximate quotient를 만들며,
  sparse state와 query Read가 Compose되는 경우.

즉시 폐쇄:
  finite Markov state가 supplied되면 state oracle,
  history를 state로 쓰면 suffix ledger,
  pairwise distances/couplings를 저장하면 O(N^2) relation ledger,
  fixed point가 ordinary causal-state/predictive quotient면 반복.
```

## 1차 출처

- Bavarian, Ghazi, Haramaty, Kamath, Rivest, Sudan, “Optimality of Correlated Sampling Strategies,” Theory of Computing 2020: https://doi.org/10.4086/toc.2020.v016a012
- Holenstein, “Parallel Repetition: Simplifications and the No-Signaling Case,” Theory of Computing 2009: https://doi.org/10.4086/toc.2009.v005a008
- Barak et al., “Rounding Parallel Repetitions of Unique Games,” FOCS 2008: https://www.ias.edu/sites/default/files/math/csdm/08-09/bbarak_rounding_parallel_repetitions_of_unique_games.pdf

## 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM3_704_706_근본공학감사.md`
- `GLIM4_EFFICIENCY_GOAL_COMPLETION_AUDIT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE40_ADDRESS_BIRTH_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE52_BOUNDARY_HANKEL_RANK_INVARIANCE_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE89_DISCRETE_CAUSAL_ABSTRACTION_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE226_RECOMPUTE_OR_STORE_ROUTE_TRILEMMA_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE278_IDENTITY_FREE_SOFT_PARTITION_RECURSIVE_CLOSURE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE296_LOCALITY_SENSITIVE_HASH_HELPER_FREE_BUCKET_BOUND_2026-08-30.md`
