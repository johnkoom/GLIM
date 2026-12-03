# GLIM4-P 연속탐색 Cycle 274 — algorithmic description·streaming simulation 경계

작성일: 2026-08-30  
상태: `NEW_ALGORITHMIC_DESCRIPTION_AND_STREAMING_SIMULATION_BOUND__FIXED_CODE_RESOURCE_ROUTE_BLOCKED_REPEAT__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. 이전 턴 진전과 활성 GOAL 카드

Cycle273은 가역 recoding의 finite-n minimax exact invariance와 `logarithmic dimension saving` 대
`linear misspecification loss` 경계를 권위 파일에 고정했다. 이는 실제 진전이다.

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 잃지 않은 채,
  말뭉치의 동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 general predictor를 찾는다.

현재 미해결 병목:
  statistical minimax와 entropy에서는 fixed invertible recoding 자체의 이득이 없다.

이번 질문:
  algorithmic description, time-bounded description, streaming memory/delay/circuit depth에서는
  canonical GLIM recoding이 TOKEN+compiler보다 asymptotically 작은 predictive mechanism을 만드는가.

직접 측정값:
  description bits, transducer states, per-character time, online memory, delay,
  circuit size/depth, common BPC, TRUE/SHUFFLE/TOKEN total cost.

성공 시 달라지는 것:
  같은 predictive law를 GLIM literal execution이 더 짧거나 더 작은 online resource로 실행한다.

범위 우회 방지:
  compiler/codebook compression을 dynamic semantic State/Write/Read 성공으로 합산하지 않는다.
```

## 1. 문헌에서 성립하는 정확한 양성

Kolmogorov의 algorithmic information은 object를 출력하는 가장 짧은 program의 길이로 정의된다. optimal
description method의 invariance theorem은 다른 computable description method와의 차이를 method-dependent
additive constant로 제한한다.

resource-bounded Kolmogorov complexity에서는 같은 강도의 무조건적 constant-overhead invariance가 자동으로
성립하지 않는다. machine simulation에는 time overhead가 붙는다. Destombes와 Romashchenko가 정리한 표준형도
일반 machine `V`를 universal machine으로 모사할 때 `poly(t)` 또는 multi-tape에서 `c*t*log(t)` 시간 허용 뒤
description 길이의 additive constant를 보장한다.

따라서 **strict time budget에서는 representation/machine choice가 실제 차이를 만들 수 있다**는 좁은 명제는 맞다.
다만 GLIM↔TOKEN 변환은 arbitrary machine simulation이 아니라 fixed finite-alphabet bounded-length transduction이라
훨씬 싼 특수형이다.

## 2. 새 정리 1 — fixed computable bijection의 plain description 경계

고정 한글 문자열 `x`와 prefix-free injective GLIM compiler `phi`를 생각하자. encoder와 unique decoder가 모두
computable이므로 shortest program 뒤에 fixed encoder 또는 decoder를 붙일 수 있다.

```text
K(phi(x)) <= K(x) + K(phi) + O(1)
K(x)      <= K(phi(x)) + K(phi^-1) + O(1)
```

따라서

```text
|K(phi(x)) - K(x)| <= c_phi
```

이며 `c_phi`는 corpus 길이와 무관한 compiler-description constant다. 길이 `n` character에 대한 amortized
difference는 `c_phi/n -> 0`이다.

canonical GLIM formula가 random SHUFFLE table보다 훨씬 짧을 수는 있다. 그러나 그 차이는
`K(phi_TRUE)` 대 `K(phi_SHUFFLE)`의 **codebook/compiler prior**다. 학습된 동적 relation law나 semantic
predictive state의 description 감소가 아니다.

## 3. 새 정리 2 — Levin-style length+log-time도 O(1) 차이다

time-aware description을 다음처럼 두자.

```text
Kt(x) = min_p [ |p| + log2 time(p) ]
```

GLIM codeword 최대길이를 `L`, 최소길이를 1 이상인 상수라 하자. `n` characters를 출력하는 program은 출력에만
`Omega(n)` 시간이 필요하다. 그 output을 fixed encoder로 통과시키는 추가시간은 `O(Ln)`이므로 원래 실행시간
`T>=cn`에 대해

```text
T_phi <= a*T + b*n <= a'*T
log2 T_phi <= log2 T + log2 a'
```

다. program에는 fixed encoder description만 더 붙는다. decoder 방향도 같다. 따라서 GLIM↔TOKEN의 bounded-length
fixed transduction 아래 Levin-style complexity 차이도 `O(1)`이다.

strict `K^t`에서 정확히 같은 숫자 `t`만 허용하면 constant-factor slowdown 때문에 값이 달라질 수 있다. 하지만
constant-factor 시간 확대에 닫힌 usual asymptotic class에서는 separation이 없고, 실제 하드웨어 constant는
same-device benchmark로만 주장할 수 있다.

## 4. 새 정리 3 — streaming time·space·delay 양방향 모사

문자집합 `Sigma`와 `phi`가 fixed이고 `|phi(c)|<=L`이라 하자. GLIM bit algorithm `A=(M,U,R)`를 TOKEN algorithm
`B`가 다음처럼 exact 실행한다.

```text
for character c:
  for bit b in phi(c):
    M <- U(M,b)
```

그러면 character length `n`에서

```text
time_B(n)  <= time_A(Ln) + O(Ln)
space_B(n) <= space_A(Ln) + O(1)
delay_B    <= delay_A + O(L)
```

이다. GLIM bitstream에서 token predictor를 실행하는 반대 방향도 prefix-free decoder의 finite state와 최대 `L`
delay를 붙이면 동일하다. encoder/decoder의 state·lookup/formula·circuit는 corpus `n`과 무관한 fixed constant다.

따라서 fixed Hangul alphabet에서 reversible code alone은 asymptotic time class, streaming-space class, delay class,
circuit family를 바꾸지 않는다. constant factor와 memory layout은 바꿀 수 있다.

## 5. transducer Compose는 양성이지만 semantic Compose가 아니다

prefix decoder의 finite state set을 `Q`라 하고 segment `s`가 decoder state에 만드는 전이를 `T_s:Q->Q`라 하자.

```text
T_(A++B) = T_B o T_A
```

이므로 fixed transducer summary는 function composition으로 exact associative Compose된다. segment가 codeword
중간에서 끝나도 boundary decoder state가 이를 보존한다. 이는 실제 GLIM-C 양성이다.

그러나 predictor semantic state `M`의 segment action은 그대로 남는다. `M`이 arbitrary relation ledger면 ledger,
fixed vector면 vector, learned program이면 program search다. compiler state `Q`의 작은 Compose가
`Compose(M_A,M_B)`를 새로 만들지 않는다.

## 6. character probability와 branch probability의 exact 동치

character predictor가 `p(c|h)`를 준다면 GLIM prefix `u`에서 다음 branch probability를

```text
p(b | u,h)
  = sum_[c: phi(c) starts with ub] p(c|h)
    / sum_[c: phi(c) starts with u] p(c|h)
```

로 정의할 수 있다. codeword path의 branch product는 정확히 `p(c|h)`가 된다. 반대로 normalized GLIM branch
conditionals는 각 leaf path product로 character distribution을 정의한다.

따라서 hierarchical GLIM output은 dense token distribution과 표현력상 동치다. branch on-demand 계산이 모든 leaf
logit 계산을 피할 가능성은 있지만, 그것은 output engineering이다. 실제로 CEPS는 MAC 감소에도 `2.32x` 느렸고,
GLIM3-631 hierarchical softmax는 이론 MAC `3.63x` 감소에도 CPU에서 dense보다 `2.1~2.5x` 느렸다. irregular
branch/gather constant가 이론 절약을 먹었다.

## 7. SHUFFLE codebook complexity 혼입

random permutation compiler는 worst case에 permutation table 자체를 저장해야 하므로 canonical formula보다
description이 클 수 있다. 이를 그대로 total MDL에 넣으면 TRUE가 이기는 이유는 예측이 아니라 이미 정해진
alphabet codebook의 압축성이다.

두 질문을 분리해야 한다.

```text
predictive-law ownership:
  compiler를 모든 arm에 side information으로 주고 K(data,model | compiler)를 비교

compiler/codebook ownership:
  compiler bits까지 charge하되 결과를 GLIM-C representation saving으로만 기록
```

SHUFFLE에는 큰 random table을 물리고 TRUE에는 작은 공식만 주면서 그 차이를 semantic sample efficiency라고
부르면 대조군 혼입이다. 반대로 compiler를 모두 공짜로 주면 Cycle273의 finite-n recoding invariance가 적용된다.

## 8. growing alphabet만 형식적 탈출구다

alphabet size `V_n`이 problem size와 함께 무한히 자라고 canonical compiler는 fixed grammar로 새 symbol을 생성하지만
TOKEN codebook은 `Omega(V_n log V_n)` bits를 요구한다면 additive constant 논증은 깨질 수 있다.

그러나 현재 GLIM character alphabet은 11,172 Hangul syllables와 special을 포함한 fixed finite set이다. word type은
open-ended하지만 TOKEN control도 fixed Unicode character sequence로 word를 compositionally 나타낼 수 있다.
word-level atomic table과 character-level GLIM을 비교하면 tokenization granularity와 sequence length가 함께 바뀐다.

더 중요한 점은 새 **semantic relation key**가 character code로 결정되지 않는다는 것이다. relation/object identity가
unbounded라면 그 mapping은 learner가 학습·저장해야 하며 GLIM compiler가 대신하지 않는다. 이 경우에만 compiler
constant 밖의 비용이 생기지만, 바로 현재의 address/Write/query birth 병목으로 돌아간다.

## 9. 가상 ARDI 여섯 메커니즘 감사

`ARDI = Algorithmic Resource-bounded Direct Interpreter`를 가장 강하게 잡아도 다음과 같다.

### State

fixed GLIM encoder/decoder state `Q`와 기존 predictor state `M`. `Q`는 작지만 semantic information은 전부 `M`에 있다.

### Write(address, value)

compiler가 token을 GLIM bits로 바꿔 기존 `U`에 공급한다. `U`의 address/value binding은 바뀌지 않고 새 relation
address가 생기지 않는다.

### Compose(S_A, S_B)

transducer state action은 exact function composition된다. predictor state Compose는 기존 `M`의 성질 그대로다.

### Read(query, state)

GLIM branch와 token leaf distribution을 exact 상호변환한다. 기존 predictor가 만들지 못한 semantic query를
transducer가 만들지 않는다.

### Credit

log loss gradient/count를 같은 `U`에 전달한다. code path credit schedule은 달라질 수 있으나 fixed simulation이
동일 schedule을 재생할 수 있다.

### LegalOutput

prefix-free grammar와 forced path로 mass 1을 exact 보장한다. 이는 GLIM-C의 확정 양성이다.

## 10. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  exact compiler invariant와 finite-state execution은 결과를 바꾸지 않고 저장·출력 연산을 줄일 수 있다.

검증된 성공원리 B:
  predictive evidence와 address/value/query state는 compiler와 분리해 보존해야 한다.

사용하는 GLIM 근본 구조:
  prefix-free legal execution, bounded codeword, forced path, canonical formula를 직접 쓴다.

형식 계약:
  양방향 exact recoding, mass 1, bounded-delay transduction, compiler/predictor cost 분리.

공학 경로:
  packed input과 fixed bit operations은 빠를 수 있으나 branch/gather는 실제 실측에서 느렸다.
  asymptotic claim 대신 same-device latency, memory, energy를 각각 측정해야 한다.

generic 부분:
  Kolmogorov description, resource-bounded simulation, FST composition, hierarchical probability tree.

GLIM 고유분:
  small canonical compiler와 legal/OOV execution. dynamic semantic predictive state는 아니다.

미확인:
  fixed predictor quality에서 실제 native bit hardware가 dense kernel보다 큰 constant-factor 우위를 내는가.
```

## 11. 실패사 환원

```text
Cycle54:
  LCC compiler saving·재투자는 real이지만 GLIM-P state가 아니고 T64 storage/slope에 진다.

Cycle56:
  fixed alphabet reversible code는 circuit class를 바꾸지 않는다는 정리를 이미 고정했다.

Cycle116:
  bounded-length streaming simulation을 재기록한 반복으로 이미 판정됐다.

Cycle149:
  FST는 LM distribution을 단위계 사이로 옮기지만 model parameter·semantic state를 만들지 않는다.

Cycle150:
  TOKEN+compiler가 GLIM literal update를 constant-cost exact 실행한다.

Cycle157:
  time-bounded Kolmogorov universal induction은 complexity oracle/assumption이지 실행 mechanism이 아니다.
```

따라서 algorithmic/resource-bounded 이름으로 fixed-code predictor를 구현하는 것은 반복이다. 이번 cycle의 새 진전은
plain K뿐 아니라 Levin-style length+log-time, streaming delay와 FST Compose까지 동일한 fixed-wrapper 경계에
묶었다는 점이다.

## 12. 최종 판정

`NEW_ALGORITHMIC_DESCRIPTION_AND_STREAMING_SIMULATION_BOUND__A_FIXED_COMPUTABLE_BIJECTIVE_GLIM_COMPILER_CHANGES_PLAIN_KOLMOGOROV_DESCRIPTION_BY_AT_MOST_AN_ADDITIVE_COMPILER_CONSTANT__LEVIN_STYLE_LENGTH_PLUS_LOG_TIME_CHANGES_BY_O1_BECAUSE_BOUNDED_LENGTH_FINITE_STATE_TRANSCODING_ADDS_ONLY_CONSTANT_FACTOR_TIME_AND_CONSTANT_SPACE__PREFIX_FREE_TRANSDUCER_COMPOSES_WITH_FINITE_BOUNDARY_STATE_AND_EXACTLY_TRANSPORTS_CHARACTER_PROBABILITY_TO_BRANCH_PROBABILITY__RANDOM_SHUFFLE_CODEBOOK_COMPLEXITY_IS_A_COMPILER_PRIOR_CONFOUND_NOT_DYNAMIC_PREDICTIVE_OWNERSHIP__FIXED_HANGUL_ALPHABET_YIELDS_NO_ASYMPTOTIC_MEMORY_DELAY_OR_CIRCUIT_CLASS_SEPARATION__THIS_REPEATS_CYCLE56_116_150__NO_SEMANTIC_STATE_WRITE_READ_OR_CREDIT__NO_READY_CANDIDATE`

ARDI 코드·학습·CPU/GPU 실험은 실행하지 않는다.

## 13. 다음 비동형 frontier

다음에는 fixed alphabet 가정을 실제로 깨는 **growing open-world symbol/relation inventory**를 감사한다. canonical
GLIM grammar가 새 word·relation key의 description과 cold-start predictive state를 sublinear하게 만들고, TOKEN의
growing codebook·lexical residual보다 작은 total memory를 내는지 형식화한다.

관문은 character OOV 조립을 다시 확대하지 않는 것이다. TOKEN도 fixed character sequence를 쓸 수 있으므로,
GLIM proper parts가 unseen **relation behavior**의 Write address와 later Read query까지 조립하고 nonlocal mass
`>=5%`를 가져야 한다. Cycle53/150의 open-world 경계와 동일하면 즉시 `BLOCKED_REPEAT`로 닫는다.

## 14. 1차 문헌

- A. N. Kolmogorov, “Three Approaches to the Definition of the Concept Quantity of Information,” Problems of Information Transmission 1(1), 1965. https://www.mathnet.ru/eng/ppi68
- J. Destombes, A. Romashchenko, “Resource-Bounded Kolmogorov Complexity Provides an Obstacle to Soficness of Multidimensional Shifts,” STACS 2019. https://doi.org/10.4230/LIPIcs.STACS.2019.23
- L. A. Levin, “Universal Sequential Search Problems,” Problems of Information Transmission 9(3), 1973. https://www.mathnet.ru/eng/ppi914
- V. Snæbjarnarson et al., “Transducing Language Models,” 2026. https://arxiv.org/abs/2603.05193

