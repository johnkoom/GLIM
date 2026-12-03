# GLIM4-P 연속 탐색 Cycle 278 — identity-free soft partition의 재귀폐쇄 경계

- 날짜: 2026-08-30
- 단계: 문헌·수학·형식·공학 감사
- 실행: 코드 0, 학습 0, CPU/GPU 0
- 종이 후보: `GISPR` (`GLIM Identity-free Soft Partition Read`)

## 활성 GOAL 카드

~~~text
활성 GOAL:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 predictive State/Write/Read에 보존하면서,
  동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 general predictor를 찾는다.

Cycle277의 미해결 병목:
  hard task/sense partition과 persistent label은 assignment·alignment·route 비용이 자란다.

이번 직접 질문:
  single task/sense ID를 고르지 않고 unlabeled partition posterior를 전부 marginalize하면,
  fixed/conjugate sufficient state로 exact Write·Compose·Read를 닫을 수 있는가.

성공 시 달라지는 것:
  label switching과 hard alignment 없이도 raw GLIM에서 미래 behavior를 선택 예측하고,
  posterior state가 corpus 길이보다 작은 닫힌 대수로 합성된다.

범위 잠금:
  hard MAP cluster, artificial relabeling, CRP count표, HBR block ledger,
  generic PSR/RNN belief vector를 새 GLIM 원리로 재명명하지 않는다.
~~~

## 문헌에서 확인한 진짜 양성

identity-free Bayesian prediction은 실제로 가능하다. Blackwell-MacQueen Polya urn에서 latent atom 자체가 직접
관측될 때 다음 atom의 분포는 base measure와 지금까지 관측된 atom empirical measure만으로 닫힌다.

~~~text
P(theta_(n+1) in A | theta_1:n)
  = [alpha H(A) + sum_i 1(theta_i in A)] / (alpha+n).
~~~

component 이름은 필요 없고, 같은 atom의 multiplicity와 atom value만 있으면 된다. Hansen-Pitman의 species-sampling
prediction도 observed distinct values와 현재 partition의 block sizes를 사용한다. 이것은 `label 이름을 없애도 exact
posterior predictive가 가능하다`는 명확한 양성이다.

그러나 mixture observation에서는 atom `theta_i`가 직접 보이지 않고 `y_i ~ F(theta_i)`만 보인다. Neal의 DPM
알고리즘은 posterior component association indicator를 Markov chain state에 남겨 sampling하며, exact posterior
expectation은 관측이 몇 개보다 많으면 infeasible하다고 구분한다. Xu-Heller-Ghahramani도 exact DPM inference 대신
exponentially many data partitions를 합산하는 tree approximation을 제안한다.

따라서 양성의 정확한 범위는 다음이다.

~~~text
directly observed reusable atom:
  empirical atoms + counts -> exact label-free Polya prediction

latent atom behind mixture emission:
  observations -> posterior over associations/partitions -> marginal prediction
  exact generic compact state is not supplied by the prior alone
~~~

## 정리 1 — 한 번의 marginal Read와 재귀 predictive State는 다르다

hidden law `H`가 `SAME` 또는 `FLIP`이라고 하자. 첫 bit `Y1`은 두 law 모두 fair다.

~~~text
H=SAME: Y2 = Y1
H=FLIP: Y2 = 1-Y1
P(H=SAME)=w
~~~

모든 `w`에서 현재 one-step marginal은 같다.

~~~text
P(Y1=0)=P(Y1=1)=1/2.
~~~

따라서 현재 next-choice distribution 하나만 저장하면 모든 `w`가 같은 state가 된다. 그러나 `Y1=0`을 관측한 뒤

~~~text
P(Y2=0 | Y1=0) = w.
~~~

이므로 다음 Write와 Read는 `w`에 따라 달라진다. 현재 marginal은 exact recursive update에 충분하지 않다. 보존해야
하는 것은 label 이름이 아니라 미래 관측 뒤 달라질 **관계법칙 posterior**다.

일반적으로 partition `pi`의 posterior weight를 `w_pi`, future test/query `q`의 answer law를 `F[q,pi]`라 두면

~~~text
prediction(q) = sum_pi F[q,pi] w_pi.
~~~

현재 한 query의 합만 같아도 future conditioning 뒤 필요한 다른 합은 다를 수 있다. exact state는 모든 future
extension에 같은 분포를 주는 posterior들을 quotient한 predictive equivalence class여야 한다. test matrix가
predictive-distinct partition point masses를 전부 구별하면 최소한 `Bell(n)`개의 state endpoint, 즉
`log2 Bell(n)` 구별정보가 다시 필요하다. arbitrary soft weights까지 finite precision `epsilon`으로 보존하면 필요한
weight 자유도와 정밀도 비용도 추가된다.

반대로 test matrix rank가 작아 compact quotient가 가능하면 그것은 finite belief state, WFA/PSR/causal-state 또는
conjugate sufficient-statistic model이다. 이 generic 양성은 맞지만 Cycle16/52/89의 predictive quotient와 같다.

## 정리 2 — exchangeability는 순서 label을 없애지만 atom ledger를 없애지 않는다

direct Polya urn에서 순서와 arbitrary component 번호는 버릴 수 있다. 남는 exact state는

~~~text
{distinct observed atom value -> multiplicity} + base measure parameters.
~~~

atom alphabet이 고정 finite이면 count vector로 닫힌다. open-world atom이면 distinct atom dictionary와 count가 함께
자란다. GLIM literal을 atom으로 두면 dictionary를 succinct bit trie로 만들 수 있지만 character TOKEN도 같은 literal
equality를 보존한다. atom을 semantic sense/relation으로 두면 그 atom을 관측에서 식별하는 문제가 다시 생긴다.

즉 exchangeability가 제거하는 것은 occurrence order와 label permutation이지 다음은 아니다.

~~~text
- distinct atom content
- latent observation-to-atom association
- component-specific payload
- later query-to-component route
~~~

## 정리 3 — segment-local soft marginals는 exact Compose되지 않는다

segment A와 B가 각각 fair binary latent variable `U_A,U_B`의 marginal만 저장한다고 하자.

~~~text
S_A: P(U_A=0)=P(U_A=1)=1/2
S_B: P(U_B=0)=P(U_B=1)=1/2
~~~

두 global law는 같은 local state 쌍을 만든다.

~~~text
world EQUAL:    U_A = U_B always
world OPPOSITE: U_A != U_B always
~~~

하지만 cross-segment query `U_A=U_B?`의 확률은 각각 1과 0이다. local posterior marginal만으로는 joint coupling을
복원할 수 없다. exact Compose에는 shared atom/parameter, cross-boundary factor, provenance, raw sufficient observation
또는 coupling posterior가 필요하다.

공유 global parameter와 conditional independence가 명시되고 두 state가 그 parameter의 complete conjugate sufficient
statistics를 갖는 특수 family에서는 natural parameter를 더해 Compose할 수 있다. 그러나 이는 source law를 제한한
generic exponential-family 양성이다. latent sense alignment와 arbitrary relation payload까지 자동으로 닫히지는 않는다.

## 가장 강한 종이 후보 GISPR

~~~text
State:
  GLIM-C legal state
  + label-invariant posterior over predictive partitions 또는 exact predictive quotient
  + observed atom/component sufficient statistics
  + open-world atom content와 query route residual.

Write(address,value):
  새 causal observation의 likelihood를 각 partition/component hypothesis에 곱해 normalize한다.
  direct atom 관측이면 count update로 닫히지만 latent sense membership이면 association posterior를 갱신한다.

Compose(S_A,S_B):
  known shared conjugate parameter의 complete sufficient statistics는 add 가능하다.
  independent latent partitions의 marginals만으로는 cross-segment coupling을 복원하지 못한다.

Read(query,state):
  모든 partition/component를 marginalize해 label-invariant next-choice distribution을 낸다.
  one-step Read는 성공하지만 arbitrary payload selective Read에는 query-dependent component law가 필요하다.

Credit:
  next legal-choice log loss로 posterior weights와 sufficient statistics를 Bayesian update한다.
  predictive-equivalent hypotheses만 안전하게 merge할 수 있다.

LegalOutput:
  posterior predictive score를 GLIM-C legal branches에 넣어 mass 1로 normalize한다.
  legality는 posterior state의 재귀폐쇄나 route를 만들지 않는다.
~~~

## 기존 실패 계열 환원

| 가까운 계열 | 같은 상태 불변량 | 판정 |
|---|---|---|
| Cycle16 rate-distortion | soft posterior가 recursive right-congruence여야 함 | PSR/RNN 또는 ledger |
| Cycle45 version space | hypothesis weights와 distinguishing witnesses | noise면 weighted expert state 성장 |
| Cycle52 Hankel rank | exact future-test quotient dimension | 가역 GLIM 경계 rank 불변 |
| Cycle89 causal abstraction | whole-future predictive equivalence | address/value selective memory 아님 |
| Cycle146/148 CRP-HBR | partition prior + block sufficient counts | TOKEN class model로 exact simulation |
| Cycle228 type Aggregate | identity-free posterior/count | content-specific future law 평균 손실 |
| Cycle261 RFS association | hypotheses marginalization | occurrence route와 trajectory posterior 성장 |
| Cycle270 credal marginal | local marginals의 unknown coupling | full joint factor/provenance 필요 |

Cycle278의 새 증거는 `label switching은 피할 수 있다`와 `one-step marginal은 recursive state가 아니다`를 분리한
것이다. 그러나 GISPR 자체는 predictive quotient/weighted version space/CRP ledger 계열과 동형이다.

## 근본·형식·공학 카드

~~~text
근본 구조:
  canonical GLIM path는 direct literal atom과 legal choice를 exact하게 관측한다.
  latent semantic atom/partition은 compiler trace에 직접 나타나지 않는다.

형식 계약:
  State는 현재 next marginal뿐 아니라 모든 future continuation 아래 Bayesian update가 well-defined한
  predictive equivalence/right-congruence여야 한다. Compose는 local marginals가 아닌 joint coupling을 보존해야 한다.

공학 경로:
  direct finite atoms이면 count vector가 작다. open-world atoms, latent assignments, component likelihood,
  posterior particles/factors, route와 finite-precision weight bytes를 모두 total state로 센다.

generic 부분:
  Polya urn, DP/DPM, Bayesian model averaging, conjugate sufficient statistics, belief filtering,
  WFA/PSR/causal state, MCMC/variational partition inference.

GLIM 고유 가능분:
  canonical proper-part observations가 controls보다 posterior predictive rank, atom/residual bytes 또는
  nonlocal prequential regret를 줄이고 같은 path가 Write·Compose·Read에 남는 부분.

미확인:
  natural high-mass semantic partition posterior가 canonical GLIM에서 작고 닫힌 sufficient state를 갖는가.
~~~

## matched TRUE/SHUFFLE/TOKEN 관문

~~~text
공통:
  동일 literal/context observations, prior family, posterior approximation budget,
  atom dictionary, component likelihood, particles/factors, route와 state precision.

TRUE:
  canonical GLIM proper-part path가 posterior state와 online update의 observable sufficient statistic.

SHUFFLE:
  code length/exposure/hierarchy multiset이 같은 permuted path.

TOKEN:
  동일 raw character/literal observations와 용량의 Bayesian predictor.

필수 성공:
  far legal-choice affected mass >= 5%
  TRUE local/body gain >= 0.05 BPC
  TRUE - max(SHUFFLE,TOKEN) >= 0.03 BPC
  law+posterior+atoms+assignments+factors+route 총 prequential bits 감소
  query-remove/type-permute/content-permute 절제가 예상대로 붕괴
~~~

현재 새 GLIM-owned sufficient statistic이나 natural nonlocal ownership 증거가 없어 이 관문을 실행할 후보가 아니다.

## 최종 판정

~~~text
State       = LABEL-INVARIANT BELIEF VALID / GENERIC POSTERIOR OR GROWING ATOM LEDGER
Write       = CLOSED_FOR DIRECT CONJUGATE ATOMS / LATENT ASSOCIATION POSTERIOR GROWS
Compose     = PASS_FOR COMPLETE SHARED SUFFICIENT STATS / LOCAL MARGINALS FAIL
Read        = ONE-STEP MARGINAL PASS / RECURSIVE AND SELECTIVE READ UNRESOLVED
Credit      = BAYES LOGLOSS UPDATE PASS / GENERIC
LegalOutput = PASS_BY_GLIM-C

label-free marginal prediction = VALID_GENERIC_POSITIVE
current one-step marginal as full state = FALSE
fixed exact state = ONLY UNDER RESTRICTED FINITE-RANK OR CONJUGATE LAW
new GLIM-owned state invariant = NONE
READY_FOR_APPROVAL = NO
~~~

판정문:

~~~text
NEW_IDENTITY_FREE_SOFT_PARTITION_RECURSIVE_CLOSURE_BOUND__BAYESIAN_PREDICTION_CAN_MARGINALIZE_ALL_COMPONENT_LABELS_AND_BLACKWELL_MACQUEEN_PREDICTION_IS_EXACT_WHEN_REUSABLE_ATOMS_ARE_DIRECTLY_OBSERVED__A_CURRENT_ONE_STEP_MARGINAL_IS_NOT_A_RECURSIVE_PREDICTIVE_STATE_BECAUSE_DIFFERENT_HIDDEN_RELATION_LAW_POSTERIORS_CAN_GIVE_THE_SAME_NEXT_DISTRIBUTION_BUT_DIFFERENT_DISTRIBUTIONS_AFTER_THE_SAME_OBSERVATION__AN_EXACT_STATE_MUST_PRESERVE_THE_POSTERIOR_QUOTIENT_FOR_ALL_FUTURE_TESTS__DIRECT_POLYA_SUFFICIENCY_RETAINS_THE_DISTINCT_ATOM_DICTIONARY_AND_COUNTS__LATENT_MIXTURE_OBSERVATIONS_REQUIRE_ASSOCIATION_OR_PARTITION_INFERENCE__SEGMENT_LOCAL_SOFT_MARGINALS_DO_NOT_COMPOSE_WITHOUT_THEIR_CROSS_BOUNDARY_COUPLING__FINITE_CLOSED_QUOTIENTS_REDUCE_TO_SEALED_WFA_PSR_CAUSAL_STATE_CONJUGATE_COUNT_OR_WEIGHTED_VERSION_SPACE_FAMILIES__NO_GLIM_OWNED_STATE_INVARIANT__NO_READY_CANDIDATE
~~~

상태는 `NEW_SOFT_MARGINAL_RECURSIVE_CLOSURE_BOUND__BLOCKED_REPEAT__NO_READY_CANDIDATE`다. 코드·학습·CPU/GPU를
열지 않는다. hard label은 제거할 수 있지만 predictive law·atom·coupling·route 정보는 제거되지 않는다.

## 다음 비동형 감사

exclusive partition 대신 한 occurrence가 여러 sparse predictive feature를 동시에 갖는 exchangeable **feature
allocation**을 감사한다. partition의 `정확히 한 block` 제약을 실제로 버리는 비동형 방향이다.

~~~text
다음 질문:
  beta-Bernoulli/Indian-buffet식 sparse overlapping feature allocation에서
  canonical GLIM C/J/T·proper-part가 observable feature seed가 되어,
  hard sense ID 없이 동적 behavior를 조립·보존·선택 읽는가.

비동형 관문:
  - mutually exclusive partition이 아닌 multi-membership을 실제 사용
  - latent feature label permutation과 membership matrix 비용 포함
  - additive Aggregate가 content-specific interaction을 잃는지 검사
  - Boolean feature matrix/associative ledger/서브문자 n-gram 반복 여부 선검사
  - TRUE proper parts가 TOKEN substring과 matched SHUFFLE보다 큰 nonlocal residual 감소를 내야 함
~~~

핵심은 polysemy를 partition 하나로 고르는 대신 sparse feature 조합으로 만들 때 GLIM proper-part가 dynamic semantic
feature의 관측주소가 될 수 있는지다.

## 1차 출처

- Blackwell, MacQueen, *Ferguson Distributions via Polya Urn Schemes*:
  https://doi.org/10.1214/aos/1176342372
- Hansen, Pitman, *Prediction Rules for Exchangeable Sequences Related to Species Sampling*:
  https://statistics.berkeley.edu/tech-reports/520
- Neal, *Markov Chain Sampling Methods for Dirichlet Process Mixture Models*:
  https://doi.org/10.1080/10618600.2000.10474879
- Xu, Heller, Ghahramani, *Tree-Based Inference for Dirichlet Process Mixtures*:
  https://proceedings.mlr.press/v5/xu09a.html

## 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE16_PREDICTIVE_RATE_DISTORTION_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE45_VERSION_SPACE_COMPRESSION_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE52_BOUNDARY_HANKEL_RANK_INVARIANCE_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE89_DISCRETE_CAUSAL_ABSTRACTION_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE146_HBR_KT_PARTITION_PRIOR_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE228_RELATION_TYPE_AGGREGATE_REPEAT_BLOCK_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE261_VARIABLE_CARDINALITY_SET_ORIGIN_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE277_PREDICTIVE_TASK_PARTITION_INFORMATION_BOUND_2026-08-30.md`
