# GLIM4-P 연속탐색 Cycle 84 — RAPI 인증묶음 Credit 합성

작성일: 2026-08-29  
대상: `GLIM4-P/RAPI`  
상태: `RAPI_PAPER_MECHANISM_COMPLETE__BLOCKED_ON_NATURAL_ORACLE_AND_SEARCH_BOUND`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
활성 GOAL:
  GLIM 문자-비트 직접치환과 합법 실행·조립을 유지하며,
  동적 관계를 학습·보존·선택 읽기하는 GLIM 고유 일반 예측기관.

현재 병목:
  RAPI의 encoder/decoder/causal clause를 자연 next-choice 오차가
  어떤 단위로 만들고 지우는지 구조 Credit이 미정이었다.

이번 감사의 직접 메커니즘:
  latent predicate를 단독으로 발명하지 않고
  `encoder + decoder + NextChoice causal path + scalar weight` 인증묶음으로만 승격한다.

직접 측정값:
  묶음 전후 prequential NLL, reconstruction, MDL, ledger bytes,
  proof reachability, argument necessity, matched TRUE/SHUFFLE/TOKEN 차이.

우회 방지:
  외부 relation label이나 응용과제가 아니라 natural legal next-choice만 target으로 쓴다.
```

## 새 문헌 조각 — 확률 event rule의 Credit은 실제로 존재한다

Logical Summary Markov Model(LSuMM)은 event sequence에서 역사 predicate를 조건으로 다음 event의
확률을 내는 논리규칙을 학습한다. log likelihood와 BIC로 count/order summary rule을 greedy하게
분할하며, 다섯 real-world event dataset에서 해석 가능한 baseline들을 대체로 개선했다.

근거: https://www.ijcai.org/proceedings/2023/0629.pdf

이 결과가 주는 양성은 제한적이지만 정확하다.

```text
맞음:
  vector 없이도 event history의 Boolean/logical rule 구조와 scalar probability를
  probabilistic next-event loss로 선택할 수 있다.

틀림:
  이 논문이 raw text에서 predicate를 발명했다.
```

논문은 event label set을 이미 알고, look-back/order/count/unique predicate를 사람이 정의하며,
학습 알고리즘 설명에서는 influencing set도 주어진 것으로 시작한다. Beige Books와 Timelines도
raw 문자열이 아니라 text에서 미리 추출한 event-topic sequence다.

HPLP와 SLIPCOVER도 likelihood로 probabilistic clause structure를 학습하지만 bottom clause,
mode declaration, input predicate, target predicate가 주어진다.

- https://link.springer.com/article/10.1007/s10994-021-06016-4
- https://doi.org/10.1017/S1471068413000689

따라서 새 문헌은 `고정된 predicate language 안의 구조·weight Credit`만 해결한다. RAPI가 필요한
raw GLIM predicate signature/argument/scope birth는 별도다.

## 기존 Credit의 정확한 분해

RAPI 학습에는 서로 다른 세 Credit이 있다.

```text
C_weight:
  고정 proof graph에서 각 rule scalar weight를 next-choice NLL로 갱신.
  CBPD inside/outside 식으로 이미 정의됨.

C_clause:
  주어진 predicate들로 만든 clause를 추가·삭제·분할.
  probabilistic ILP/LSuMM의 likelihood+description penalty가 선례.

C_predicate:
  새 predicate의 arity, argument, grounding, reconstruction, predictive path를 함께 생성.
  기존 GLIM 계보에서 비어 있던 부분.
```

Cycle20의 `예측오차 anti-unification`은 term structure와 selector가 먼저 필요해 닫혔다.
따라서 오차 trace 두 개를 바로 일반화하는 수리판은 쓰지 않는다.

## 새 핵심 연산 — closed causal autoencoding certificate

새 latent predicate `p`는 다음 묶음 `u_p`가 동시에 있을 때만 존재한다.

```text
u_p = (E_p, D_p, H_p, w_p)

base facts --E_p--> p(arguments)
p(arguments) --D_p--> necessary base facts
p(arguments) --H_p--> ... --> NextChoice(site, branch)
w_p = proof에 쓰이는 scalar weight/count parameter
```

이 묶음은 다음 네 인증을 동시에 가진다.

1. `grounding`: raw GLIM-C base leaf까지 encoder proof가 있다.
2. `reconstruction`: decoder로 필요한 base relation을 되돌리고 raw leaf flip에 깨진다.
3. `query reachability`: time-directed finite path가 legal `NextChoice` head에 끝난다.
4. `necessity`: 모든 argument가 개별 intervention에서 branch proof/score를 바꾼다.

latent predicate 이름만 만들거나 reconstruction 전용 symbol, prediction에 닿지 않는 symbol,
인자가 장식인 symbol은 상태에 들어오지 못한다.

강화된 비동형 불변량:

> `RAPI의 학습단위는 raw GLIM fact로 양방향 실행되고 legal next-choice까지 인과경로가 닫힌
> predicate certificate이며, predicate·grounding·query·weight는 원자적으로 승격·삭제된다.`

이는 CBPD의 고정 Bind/Join template, Cycle20의 주어진 term anti-unification, 일반 ALP의
reconstruction-only latent와 다르다.

## natural next-choice가 만드는 target

각 legal site `s`에서 GLIM-C가 허용하는 branch 집합을 `B_s`, 실제 관측 branch를 `y_s`라 둔다.

```text
q_(s,b) = NextChoice(s,b),  b in B_s

Z_(s,b) = exp(a_(g_s,b))
          + sum_[proof pi derives q_(s,b)] exp(weight(pi))

P(b | S_s) = Z_(s,b) / sum_[c in B_s] Z_(s,c)
```

실제 branch 하나를 positive, 나머지를 hard negative로 취급하지 않는다. 자연언어의 다음 선택은
확률적이므로 모든 legal alternative는 정규화 분모에만 들어간다.

```text
L_next = sum_s -log P(y_s | S_s)
```

따라서 외부 정답 relation, parser, teacher 없이 next-choice 자체가 확률 target을 제공한다.

## 인증묶음 구조 Credit

현재 이론을 `Theta`, 후보 인증묶음을 `u`라 두고 두 부분 부호목적을 사용한다.

```text
J(Theta)
  = L_next(Theta)
  + lambda_rec * L_reconstruct(Theta)
  + lambda_mdl * DL(Theta)
  + lambda_work * expected_bits(W_n | Theta)
```

후보의 counterfactual credit은

```text
Delta_train(u) = J(Theta) - J(Theta union {u})
Delta_drop(u)  = J(Theta minus {u}) - J(Theta)
```

이다. 한 symbol의 encoder만, decoder만, causal clause만 따로 채택하지 않는다.

### 유한한 종이 search

코드 전 정의역은 다음처럼 제한한다.

```text
U(A,L,K) =
  arity <= A,
  certificate 전체 literal 수 <= L,
  invented-predicate depth <= K,
  GLIM-C Occurrence/Before/Boundary/HasPart/Choice만 base로 사용,
  full-code lexical equality 금지,
  time-directed acyclic,
  proper-part atom >= 1,
  head reachability와 argument necessity를 만족하는 모든 certificate.
```

고정 `A,L,K`에서 `U`는 유한하다. 각 후보는 기존 theory를 고정한 채 scalar `w_u`만 맞추고,
train MDL가 줄어든 후보 중 별도 prequential fold도 좋아지는 하나만 승격한다. 실패 후보의
상위 일반화·하위 특수화는 POPPI식 sound constraint가 있을 때만 제거한다.

이 식은 구조 Credit을 블랙박스에서 실제 generate-score-promote/delete 연산으로 바꾼다.
그러나 `U`의 크기는 조합폭발할 수 있으므로 **정의 가능성과 계산 가능성을 혼동하지 않는다.**

## Compose와 online 경계

학습 중 `Theta` 변화는 구간 Compose에 넣지 않는다. 승격된 `Theta`를 고정한 inference에서만

```text
Compose(S_A,S_B)
  = LFP_Theta(M_A disjoint-union Shift(M_B) union Boundary(A,B))
```

를 사용한다. 모든 causal proof가 과거에서 미래로 향하고 exact deduplication을 하므로 node
renaming을 제외한 결합법칙을 요구한다. beam/top-k/후보 pruning은 proof semantics가 아니라
offline theory search에만 허용한다.

## 여섯 메커니즘 갱신

| 항목 | Cycle84 판정 |
|---|---|
| State | certified bundle set `Theta`, sequence-local proof ledger `W_n`, GLIM-C state |
| Write | raw occurrence tuple에 base fact를 쓰고 encoder가 latent fact를 materialize |
| Compose | fixed-Theta time-directed Datalog LFP |
| Read | legal branch별 `NextChoice` proof mass; decoder가 아니라 causal head가 query를 닫음 |
| Credit | 인증묶음 단위 `Delta_train/Delta_drop`과 inside/outside scalar credit |
| LegalOutput | GLIM-C legal branch만 exact normalization |

여섯 메커니즘은 이제 종이 위에서 모두 정의됐다. 비동형 상태 불변량도 강화됐다.

## 과거 실패사 환원

| 가까운 계열 | 같은 부분 | 이번 차이 | 아직 남은 반례 |
|---|---|---|---|
| Cycle15 program search | MDL/NLL로 symbolic structure 선택 | symbol마다 E/D/H 폐쇄 인증 | 자연 짧은 법칙과 search bound 없음 |
| Cycle20 anti-unification | residual에서 일반화 시도 | pair selector 대신 유한 certificate space 전체를 정의 | 공간이 조합폭발 가능 |
| CBPD | proof read와 inside/outside Credit | fixed skeleton이 아닌 predicate signature/argument도 묶음으로 birth | 자연 predicate 하나도 미확인 |
| ALP/POPPI | paired decoder와 predicate invention | legal next-choice causal path와 확률목적을 필수화 | structured-task bias에서 raw GLIM으로 이전 미검증 |
| LSuMM/HPLP | probabilistic logical rule structure learning | base ontology를 GLIM-C로 제한하고 latent E/D를 결합 | supplied event predicate 성공을 확대할 수 없음 |

따라서 RAPI 전체를 `일반 program search`라고 즉시 지우는 것도 틀리지만, 유한 열거식을 썼다는
이유로 scalable algorithm이라고 부르는 것도 틀리다.

## READY를 막는 정확한 두 관문

### 1. 자연 oracle

기존 문턱을 그대로 유지한다.

```text
paired certified predicate >= 1
nonlocal proof mass >= 5%
local fixed base 대비 >= 0.05 BPC
TRUE - SHUFFLE >= 0.03 BPC
TRUE - TOKEN >= 0.03 BPC
raw-leaf necessity >= 80%
```

현재 최고 nonlocal canonical ownership은 fragment graph 약 `+0.0098/+0.0122 BPC`이고,
reusable relation law는 `+0.002122 choice-BPC`다. 문턱을 충족하지 않는다.

### 2. 계산 가능한 search bound

다음 중 하나가 종이 위에서 나와야 한다.

```text
sound optimistic bound가 certificate subtree 전체를 잘라
natural 1M의 후보·grounding 수를 명시적 상한으로 제한하거나,

같은 natural data에서 유용 certificate 하나의 완전한 수기 oracle을 제시해
search가 우연한 법칙을 기다리는 것이 아님을 보인다.
```

MPL metaprimitives, bottom clause, beam search는 탐색정책 선례지만 raw GLIM에서 이 상한을
보장하지 않는다.

## 근본·형식·공학 카드

```text
근본 구조:
  GLIM-C legal choice, forced transition, HAS_PART, boundary만 base ontology로 사용.

형식 계약:
  E/D/H 폐쇄 인증, time-directed finite proof, fixed-Theta Compose,
  legal probability mass 1, raw provenance intervention.

공학 경로:
  작은 shared certificate bank + 큰 sequence-local bit/proof ledger.
  parameter 절감 가능하지만 total memory와 irregular join 비용은 별도 판정.

generic 부분:
  probabilistic ILP, Datalog, MDL search, inside/outside, scalar likelihood.

GLIM 고유분:
  proper-part certificate의 TRUE 설명길이·NLL가 동일 U(A,L,K)의 SHUFFLE/TOKEN보다
  작을 때만 인정.

미확인:
  natural language에 큰 질량의 짧은 certified predicate가 존재하고 실제로 탐색 가능한가.
```

## 최종 판정

```text
NEEDS_EVIDENCE__RAPI_NOW_HAS_COMPLETE_PAPER_CREDIT_BUT_NO_NATURAL_CERTIFICATE_OR_FEASIBLE_SEARCH_BOUND
```

Cycle83에서 미완이던 Read와 Credit은 `closed causal autoencoding certificate`로 종이상
닫혔다. 이는 권위 상태의 진전이다. 그러나 자연 GLIM certificate 1개와 search 상한이 없으므로
`READY_FOR_APPROVAL`은 아니며 코드·학습·GPU를 계속 금지한다.
