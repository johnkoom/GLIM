# GLIM4-P 연속탐색 Cycle 273 — finite-n minimax 불변성과 차원·근사오차 경계

작성일: 2026-08-30  
상태: `NEW_FINITE_N_MINIMAX_INVARIANCE_AND_DIMENSION_MISSPECIFICATION_BOUND__STRUCTURED_CODER_ROUTE_BLOCKED_REPEAT__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. 이전 턴 진전과 활성 GOAL 카드

Cycle272는 stationary ergodic source의 vector-free universal prediction 양성을 인정하면서 fixed context 하한,
가역 GLIM entropy 불변성과 growing count/dictionary state를 확정했다. 이는 권위 파일을 바꾼 실제 진전이다.

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 잃지 않은 채,
  말뭉치의 동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 general predictor를 찾는다.

현재 미해결 병목:
  asymptotic universal code는 모든 가역 arm에 공통이고 growing literal ledger를 요구한다.

이번 질문:
  canonical GLIM proper-part parameter tying이 finite-sample minimax redundancy 또는 stochastic complexity를
  matched TOKEN/SHUFFLE보다 줄이면서 lexical residual을 보존하는가.

직접 측정값:
  finite-n minimax redundancy/regret, model dimension, approximation KL, lexical exception bits,
  nonlocal affected mass, total law+route/index+exception bytes, common BPC.

성공 시 달라지는 것:
  GLIM tree가 같은 정확도에서 필요한 predictive degrees of freedom과 표본 수를 줄인다.

범위 우회 방지:
  form 압축·OOV·local output 이득을 nonlocal dynamic relation law로 합산하지 않는다.
```

## 1. 문헌에서 성립하는 정확한 양성

Shtarkov의 individual-sequence minimax regret는 source class `P`의 normalized maximum-likelihood normalizer

```text
C_n(P) = sum_(x^n) sup_(P in P) P(x^n)
Regret_n(P) = log C_n(P)
```

로 주어진다. Clarke와 Barron은 regular `d`-dimensional parametric family의 Bayes redundancy가
`(d/2) log n + constant`로 자람을 보였다. Rissanen은 Fisher information을 포함한 stochastic complexity와
maximum-likelihood code를 정식화했다. Xie와 Barron은 alphabet size `K`인 memoryless source의 minimax
expected redundancy가 주항 `(K-1)/2 log(n/(2*pi*e))`를 가짐을 보였다.

따라서 **진짜 parameter tying이 effective dimension을 줄이면 finite-sample estimation redundancy를 줄일 수
있다**는 명제는 맞다. 이것이 자모·three-hot·저자원 모델의 작은 parameter와 sample-efficiency 양성이
성립할 수 있는 정보론적 자리다.

## 2. 새 정리 1 — 가역 label 치환의 finite-n minimax 정확 불변성

sequence space의 전단사 `psi:X^n -> Z^n`와 source class `P`의 pushforward `psi(P)`를 생각하자. expected
minimax redundancy를

```text
R_n(P) = inf_Q sup_(P in P) D(P || Q)
```

라 하면 모든 `Q`와 `P`를 `psi`로 함께 옮길 때 KL divergence가 변하지 않으므로

```text
R_n(psi(P)) = R_n(P)
```

이다. 이 결과는 점근식이 아니라 모든 finite `n`에서 정확하다.

Shtarkov regret도 `z^n=psi(x^n)`로 합의 index만 바뀐다.

```text
C_n(psi(P))
  = sum_(z^n) sup_(P in P) P(psi^-1(z^n))
  = sum_(x^n) sup_(P in P) P(x^n)
  = C_n(P)
```

따라서 TRUE/TOKEN/SHUFFLE이 단순 가역 재부호화이고 predictor family도 그 치환 아래 닫혀 있으면
finite-sample minimax redundancy와 regret는 정확히 같다. Cycle272의 block entropy 불변성보다 강한 결과다.

## 3. 새 정리 2 — 동형 tree tying도 worst-case minimax를 바꾸지 않는다

같은 topology, 같은 branch arity, 같은 parameter freedom을 가진 label tree에서 leaf assignment만 `pi`로
바꾸자. TRUE tree family의 모든 distribution은 leaf를 `pi`로 재명명해 SHUFFLE tree family의 distribution과
일대일 대응한다. source class 자체가 isomorphic이므로 dimension, Fisher-volume integral, NML normalizer와
minimax redundancy가 같다.

```text
같은 tree + leaf permutation + unrestricted node parameters
  => same worst-case source class geometry
  => same finite-n minimax complexity
```

canonical GLIM이 자연 corpus에서 더 잘 맞을 수는 있다. 그러나 그것은 minimax 이득이 아니라 **fixed natural
distribution과 canonical sharing law의 alignment**다. 그 alignment를 matched corpus evidence 없이 minimax
정리에서 끌어낼 수 없다.

## 4. 새 경계 — dimension 이득과 misspecification 손실의 교차

full TOKEN model family의 effective dimension을 `d_T`, GLIM tying으로 제한한 family를 `M_G`, dimension을
`d_G<d_T`라 하자. 실제 source `P`와 가장 가까운 GLIM model의 KL gap을

```text
delta_G = inf_(Q in M_G) D(P || Q)
```

라 두면 regular 조건에서 두 code의 누적 excess는 핵심적으로

```text
GLIM tied:  n * delta_G + (d_G/2) log n + O(1)
TOKEN full:                 (d_T/2) log n + O(1)
```

로 갈린다. Clarke-Barron도 true density가 model family 밖에 있으면 relative entropy가 일반적으로 `n` rate로
자란다고 명시한다.

따라서 GLIM tying은 대략

```text
n * delta_G < ((d_T-d_G)/2) log n + constants
```

인 저표본 구간에서만 이길 수 있다. `delta_G>0`가 고정이면 충분히 큰 `n`에서 linear approximation loss가
logarithmic dimension saving을 압도한다. 이는 저자원 자모 양성과 high-resource ceiling이 동시에 나타나는
이유를 형식화한다.

## 5. lexical escape를 열면 dimension이 돌아온다

GLIM shared law가 틀리는 leaf마다 자유 residual parameter를 열어 `delta_G=0`으로 만들면 exact fit은 회복된다.
하지만 모든 `N` lexical types가 독립 behavior를 가질 수 있게 하면 full TOKEN family의 degrees of freedom이
그대로 돌아온다.

shared law 밖의 예외가 정확히 `s`개이고 각 예외가 `R-1`개 대체 behavior 중 하나를 가진다면 예외 위치와 값을
지정하는 데만 최소

```text
L_exception >= log2 binom(N,s) + s log2(R-1)
```

가 필요하다. arbitrary assignment에서는 `s`가 `N`까지 가며 Cycle155의 `N log2 R` 하한으로 돌아간다.

따라서 canonical GLIM의 실제 승리조건은 다음뿐이다.

```text
s_TRUE < s_SHUFFLE,TOKEN
또는
H(behavior residual | GLIM proper parts) < matched controls
```

이는 natural predictive behavior가 canonical form과 정렬된다는 distribution-dependent 주장이다. form code가
짧다는 사실만으로는 성립하지 않는다.

## 6. token fallback mixture는 안전하지만 새 기관이 아니다

misspecification을 피하려 `Q_G`와 unrestricted `Q_T`를 반반 섞으면

```text
Q_mix = (Q_G + Q_T)/2
-log Q_mix(x^n) <= min[-log Q_G(x^n), -log Q_T(x^n)] + 1 bit
```

이다. 즉 structured model이 맞을 때 쓰고 틀리면 token model로 빠지는 안전한 universal mixture는 가능하다.

그러나 State와 연산은 두 predictor의 합집합이고 total memory를 줄이지 않는다. predictive law가 없으면 weight만
token arm으로 간다. 이는 GLIM4-02 predictive program ecology와 Cycle45의 Bayesian/expert version-space 혼합이며,
새 address·content binding이나 query를 만들지 않는다.

## 7. 가상 GMSC 여섯 메커니즘 감사

`GMSC = GLIM Minimax Structured Coder`를 가장 강하게 잡아도 다음과 같다.

### State

GLIM proper-part shared counts/rules, lexical exception rows, token fallback state, mixture evidence, GLIM-C state.
shared law가 약하면 exception/fallback state가 vocabulary·corpus와 함께 자란다.

### Write(address, value)

canonical proper-part path에 next behavior count를 쓰고 misfit leaf에는 residual을 쓴다. address는 form group이며,
raw corpus의 동적 semantic relation role이나 occurrence binding을 식별하지 않는다.

### Compose(S_A, S_B)

fixed shared sufficient counts는 더할 수 있고 exception tables는 union할 수 있다. exact data-driven model selection을
재현하려면 후보별 statistics/search evidence를 함께 보존해야 한다. bounded semantic Compose가 아니라
law+exception ledger Compose다.

### Read(query, state)

shared branch posterior와 lexical residual/fallback을 mixture한다. current query가 arbitrary past relation instance를
선택하는 Gather는 없다.

### Credit

prequential log loss와 MDL이 shared parameter, exception과 mixture weight를 갱신한다. 이미 정한 form group의
유용성은 평가하지만 새 semantic address/query를 출생시키지 않는다.

### LegalOutput

GLIM-C prefix-free grammar에서 branch product와 forced edge를 실행하면 legal mass 1이다. 이는 유효한 compiler
양성이나 GMSC의 semantic ownership을 만들지는 않는다.

## 8. matched TRUE/SHUFFLE/TOKEN 계약

finite-sample ownership 실험은 최소한 다음을 모두 맞춰야 한다.

```text
same source text, sequence sites, split and data order
same tree topology, arity, group-size multiset and model dimension
same exception count/bits, fallback capacity and search budget
same legal output and common-character BPC
same code length, choice/forced schedule
same prefix-state visit V_s and branch exposure B_(s,b)
same parameter bits, update count and total state accounting
```

이 조건에서 worst-case minimax 값은 arm permutation으로 같고, fixed natural corpus에서만 alignment 차이가 남는다.
승격에는 기존대로 nonlocal affected mass `>=5%`, TRUE-local `>=0.05 BPC`, TRUE-SHUFFLE/TOKEN 각각
`>=0.03 BPC`, 더 작은 total `law+route/index+exception+search` bits가 필요하다.

이번 문헌 재검색에서도 세 조건을 동시에 보고한 natural autoregressive study는 찾지 못했다. EACL 2023 three-hot,
Stratos 2017, KOMBO/SCRIPT는 parameter/form 또는 downstream vector-body 양성이지만 exact random legal code와
nonlocal next-loss 대조가 없다.

## 9. 실패사 환원

```text
Cycle150:
  fixed compiler를 가진 TOKEN은 GLIM online literal 알고리즘을 constant-cost로 exact 실행한다.

Cycle153:
  full-code information gain이 아니라 finite-sample regret만 GLIM 소유 슬롯이다.

Cycle155:
  lexical exception memory와 two-part total code를 명시해야 한다.

Cycle156:
  form compression은 predictive behavior compression을 함의하지 않는다.

Cycle159:
  jamo literature에는 matched nonlocal ownership 교집합이 없다.

Cycle161:
  online SHUFFLE은 prefix exposure V_s와 B_(s,b)까지 맞춰야 한다.

Cycle249:
  form ownership, nonlocality, natural mass의 verified intersection이 비어 있다.
```

따라서 `structured universal code`를 새 후보로 구현하는 것은 이 계열의 반복이다. 이번 cycle의 새 진전은
finite-n minimax exact invariance와 dimension-saving 대 linear misspecification의 교차를 하나의 하한으로 고정한
것이다.

## 10. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  실제 공유 가능한 behavior law가 있으면 parameter tying이 표본 중복도를 줄인다.

검증된 성공원리 B:
  lexical 예외는 버리지 않고 law와 분리해 exact residual로 보존해야 한다.

사용하는 GLIM 근본 구조:
  legal tree와 proper-part incidence를 sharing 후보로 쓴다. semantic alignment는 별도 증거다.

형식 계약:
  finite-n minimax invariance, legal mass 1, exception-inclusive total code, exact matched controls.

공학 경로:
  true sparse residual이면 count rows를 줄일 수 있다. generic irregular tree+fallback은 메모리와 latency를 더한다.

generic 부분:
  NML, KT/Bayes mixture, hierarchical tying, MDL model selection, expert fallback.

GLIM 고유분:
  natural nonlocal behavior residual이 canonical proper parts에서 controls보다 실제로 더 sparse한 부분만 인정한다.

미확인:
  위 residual sparsity와 5% 이상 적용질량이 raw Korean corpus에 존재하는가.
```

## 11. 최종 판정

`NEW_FINITE_N_MINIMAX_INVARIANCE_AND_DIMENSION_MISSPECIFICATION_BOUND__EXPECTED_MINIMAX_REDUNDANCY_AND_SHTARKOV_REGRET_ARE_EXACTLY_INVARIANT_UNDER_ANY_BIJECTIVE_SEQUENCE_RECODING_AT_EVERY_FINITE_N__ISOMORPHIC_TREE_TOPOLOGIES_WITH_PERMUTED_LEAVES_HAVE_THE_SAME_MODEL_DIMENSION_FISHER_GEOMETRY_AND_NML_COMPLEXITY__TRUE_PARAMETER_TYING_CAN_REDUCE_THE_LOGARITHMIC_ESTIMATION_TERM__IF_THE_NATURAL_SOURCE_LIES_OUTSIDE_THE_TIED_FAMILY_THE_APPROXIMATION_PENALTY_GROWS_AS_N_TIMES_KL_AND_EVENTUALLY_DOMINATES__FREE_LEXICAL_ESCAPE_RESTORES_THE_FULL_TOKEN_DIMENSION_WHILE_SPARSE_ESCAPE_REQUIRES_LOG_BINOMIAL_PLUS_VALUE_BITS__A_TOKEN_FALLBACK_MIXTURE_ADDS_ONLY_CONSTANT_LOGLOSS_BUT_STORES_BOTH_GENERIC_PREDICTORS__THIS_ROUTE_REPEATS_CYCLES150_153_155_156_159_161_249__NO_NATURAL_NONLOCAL_GLIM_RESIDUAL_SPARSITY_EVIDENCE__NO_READY_CANDIDATE`

GMSC 코드·학습·CPU/GPU 실험은 실행하지 않는다.

## 12. 다음 비동형 frontier

다음에는 statistical minimax가 아니라 **algorithmic/resource-bounded description invariance**를 감사한다.
computable bijection 아래 Kolmogorov/MDL 차이가 compiler description의 additive constant로 제한되는지, 그 constant가
fixed Hangul alphabet에서 per-character `O(1/n)`으로 사라지는지 확인한다.

그 뒤에도 가능한 유일한 틈은 real-time/streaming 제한에서 canonical GLIM transducer가 TOKEN+compiler보다
online memory, delay 또는 circuit depth를 asymptotically 줄이는 경우다. Cycle56/150의 constant-cost simulation으로
이미 닫히는지, growing open-world relation key에서만 달라지는지를 형식적으로 판정한다. 이는 source-class
minimax와 다른 계산복잡도 관문이며, 또 다른 MDL knob tuning은 하지 않는다.

## 13. 1차 문헌

- Yu. M. Shtarkov, “Universal Sequential Coding of Single Messages,” Problems of Information Transmission 23(3), 1987. https://www.mathnet.ru/eng/ppi811
- Bertrand S. Clarke, Andrew R. Barron, “Information-Theoretic Asymptotics of Bayes Methods,” IEEE Transactions on Information Theory 36(3), 1990. https://doi.org/10.1109/18.54897
- Jorma Rissanen, “Fisher Information and Stochastic Complexity,” IEEE Transactions on Information Theory 42(1), 1996. https://doi.org/10.1109/18.481776
- Qun Xie, Andrew R. Barron, “Minimax Redundancy for the Class of Memoryless Sources,” IEEE Transactions on Information Theory 43(2), 1997. https://www.stat.yale.edu/~arb4/publications_files/MinimaxRedundancyForTheClassOfMemorylessSources.pdf

