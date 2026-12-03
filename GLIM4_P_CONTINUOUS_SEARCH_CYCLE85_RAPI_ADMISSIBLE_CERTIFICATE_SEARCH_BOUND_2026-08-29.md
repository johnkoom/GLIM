# GLIM4-P 연속탐색 Cycle 85 — RAPI 인증묶음 admissible search bound

작성일: 2026-08-29  
대상: `GLIM4-P/RAPI`  
상태: `SOUND_SEARCH_PRUNING_DERIVED__NATURAL_FEASIBILITY_UNVERIFIED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
활성 GOAL:
  raw GLIM 관계를 보존·선택 읽기하고 matched ownership을 가진 일반 예측기관.

현재 병목:
  Cycle84의 유한 certificate space U(A,L,K)가 정의됐지만 조합폭발하여
  실제 구조 Credit이 계산 가능한지 미확인이다.

이번 감사의 직접 메커니즘:
  conjunction refinement의 support anti-monotonicity와 next-choice NLL의 0 하한으로
  모든 descendant certificate의 최대 가능 이득을 안전하게 묶는다.

직접 측정값:
  방문 후보 수, pruning ratio, peak frontier, grounding 수,
  oracle certificate 도달 여부와 exhaustiveness certificate.

우회 방지:
  새 응용이 아니라 RAPI Credit의 계산 가능성을 직접 판정한다.
```

## 문헌에서 보존할 원리

OPUS는 조건의 적용순서가 결과를 바꾸지 않는 unordered search에서 domain-specific pruning
rule과 optimistic bound를 쓰면 admissible branch-and-bound가 가능함을 보였다.

근거: https://arxiv.org/abs/cs/9512101

subgroup discovery의 optimistic estimate도 현재 pattern의 모든 specialization이 얻을 수 있는
quality를 위에서 묶고, 현재 최선값보다 작으면 subtree 전체를 안전하게 제거한다.

근거: https://pmc.ncbi.nlm.nih.gov/articles/PMC7206336/

이 원리는 RAPI encoder/decoder/causal body의 **conjunctive literal 추가**에 적용 가능하다.
그러나 OPUS 자체가 predicate를 발명하거나 자연언어에 작은 법칙이 있음을 보이는 것은 아니다.

XHAIL의 NLP 확장도 support pruning으로 규모를 늘렸지만 500 examples에서 1,800초 budget과
5GB 이하 memory를 썼고, Stanford CoreNLP의 POS facts, gold chunk examples, mode bias를 받았다.

근거: https://arxiv.org/abs/1706.05171

따라서 pruning의 존재와 raw GLIM 1M에서의 실용성을 분리한다.

## search tree 계약

Cycle84의 한 branch-head certificate를 부분 certificate `c`라 하자. refinement `d >= c`는
다음 연산만 허용한다.

```text
1. E/D/H body에 typed literal 하나 추가
2. argument equality 또는 time-order constraint 하나 추가
3. invented predicate depth를 이미 열린 argument path 안에서 한 단계 확장
```

literal conjunction의 순서는 의미를 바꾸지 않는다. canonical literal order로 중복 순열을
한 번만 방문한다. 각 refinement는 조건을 추가하므로 natural site support가 줄거나 같다.

```text
Supp(d) subseteq Supp(c)
Docs(d) subseteq Docs(c)
```

full-code equality, 미래 leaf, cyclic time edge, GLIM-C 밖 atom은 생성 단계에서 금지한다.

## 정리 1 — support와 문서 gate의 안전한 가지치기

READY 자연관문은 `support mass >= mu=0.05`와 둘 이상의 문서를 요구한다. 전체 legal site 수를
`N`이라 할 때 다음이면 모든 descendant를 즉시 제거할 수 있다.

```text
|Supp(c)| < ceil(mu*N)
or
|Docs(c)| < 2
```

refinement는 support나 document 수를 늘릴 수 없으므로 이 pruning은 false negative가 없다.

## 정리 2 — branch-specific NLL optimistic bound

현재 theory의 site `s`에서 관측 branch 확률을 `p_s(y_s)>0`라 하자. certificate head는
binary GLIM branch `b` 하나이며 weight를 `w>=0`로 둔다. 반대 방향 효과는 head branch를
뒤집은 별도 certificate로 나타내므로 표현손실이 없다.

부분 certificate `c`의 NLL 최대개선 상한을

```text
UB_NLL(c,b)
  = sum_[s in Supp(c), y_s=b] -log p_s(b)
```

로 둔다. descendant `d`는 `Supp(d) subseteq Supp(c)`이고, site loss는 0보다 작아질 수 없다.
또 `y_s != b`인 site에서 branch `b` 점수만 올리는 것은 관측 branch NLL을 개선하지 않는다.
따라서 임의의 descendant와 scalar weight에 대해

```text
Gain_NLL(d,b) <= UB_NLL(c,b).
```

proof가 여러 개 생겨도 한 site의 손실을 0 아래로 내릴 수 없으므로 상한은 유지된다.

## 정리 3 — READY threshold 직접 pruning

상한을 계산한 **같은 fit partition**의 legal-choice 수를 `N_fit`이라 하고 nat를 BPC로 바꾸면

```text
UB_BPC_fit(c,b) = UB_NLL_fit(c,b) / (N_fit * ln 2).
```

control은 후보를 채택하지 않는 `w=0`을 선택할 수 있으므로 최적화 뒤 control gain은 0 이상이다.
따라서 TRUE-control margin은 TRUE 절대 gain보다 클 수 없다.

다음 중 하나면 descendant 전체가 사전관문을 절대 통과하지 못한다.

```text
UB_BPC_fit(c,b) < 0.05
  -> local fixed base 대비 +0.05 BPC 불가능

UB_BPC_fit(c,b) < 0.03
  -> TRUE-SHUFFLE 또는 TRUE-TOKEN +0.03 BPC 불가능
```

첫 조건이 더 강하므로 실제 search에서는 `0.05`를 쓴다. matched-control 계산 전에도
TRUE의 물리적 최대 이득만으로 안전하게 닫을 수 있다.

이 pruning의 correctness는 **같은 fit partition의 목적함수와 문턱에만** 성립한다. fit 상한으로
별도 prequential fold의 gain을 불가능하다고 판정하지 않는다. 사전등록은 fit과 prequential
양쪽에서 문턱을 요구하며, fit 가지를 통과한 closed certificate만 prequential fold에서 검증한다.

질량이 정확히 5%인 certificate가 전체 `+0.05 BPC`를 만들려면 support site당 평균

```text
0.05 / 0.05 = 1.0 BPC
```

를 개선해야 한다. ownership `+0.03 BPC`도 support site당 평균 `0.6 BPC`가 필요하다.
즉 작은 약신호 rule 다수를 우연히 모으는 후보가 아니라 강한 반복관계가 필요하다.

## 정리 4 — MDL·reconstruction·working-memory까지 포함한 보수 상한

부분 certificate의 어떤 descendant도 영향을 줄 수 없는 항을 제외한 뒤, 영향 가능 base
reconstruction loss의 **보수적 상계**를 `R(c)`, 영향 가능 literal/proof working bits의
보수적 상계를 `B(c)`, 모든 descendant의 최소 추가 부호길이를 `DL_min(c)`라 하자.

```text
UB_J(c,b)
  = UB_NLL(c,b)
  + lambda_rec * R(c)
  + lambda_work * B(c)
  - lambda_mdl * DL_min(c)
```

은 `J(Theta)-J(Theta union {d})`의 보수적 상한이다. 새 certificate가 할 수 있는 최선은
support의 현재 예측·복원 손실과 작업 bit를 0까지 줄이는 것이며, 자기 description cost는
최소 `DL_min`만큼 낸다.

```text
UB_J(c,b) <= 0
```

이면 모든 descendant를 안전하게 제거한다. 이 상한이 느슨해도 correctness는 깨지지 않는다.

## search algorithm

```text
frontier <- 가장 일반적인 proper-part E/D/H partial certificates
best <- empty theory

while frontier not empty:
  c <- largest UB_J first

  if support/doc gate fails: prune subtree
  if UB_BPC_fit < 0.05: prune subtree
  if UB_J <= 0: prune subtree

  if c is closed E/D/H/weight certificate:
    fit scalar w on train only
    verify head reachability, argument necessity, reconstruction, acyclicity
    score prequential fold
    update best only by registered Delta rule

  expand c by canonical unordered refinements
```

모든 bound가 optimistic이고 canonical refinement가 `U(A,L,K)`를 빠짐없이 생성하면, 종료 시
`best`보다 좋은 certificate가 없다는 exhaustiveness certificate를 남길 수 있다.

## naive envelope — pruning 없이는 여전히 불가능하다

GLIM-C에는 59 choice states와 두 branch가 있으므로 occurrence 변수 하나당 choice literal의
raw syntactic form이 118종이다. occurrence 변수 두 개, `Occurrence/Boundary`, 두 방향
`Before`만 나열한 consistency 검사 전 catalog는 다음과 같다.

```text
F >= 2*118 + 4 + 2 = 242
```

이 catalog에서 body literal 네 개를 고르는 unordered raw 조합 수는

```text
binomial(242,4) = 139,389,580
```

이다. 이는 유효 certificate 수의 하한이 아니다. 모순 literal 제거와 typing으로 크게 줄 수
있지만 E 하나의 생성 전 envelope이고 D/H 조합과 invented depth를 넣으면 다시 커진다.
따라서 `유한하다`는 말은 실용 search bound가 아니다.

Cycle85의 optimistic bound는 false negative 없이 이 공간을 줄이는 연산을 제공하지만,
natural 1M에서 몇 개까지 줄어드는지는 아직 측정되지 않았다.

## 과거 실패 환원

| 계열 | 같은 부분 | Cycle85의 위치 |
|---|---|---|
| Cycle15 program search | symbolic hypothesis enumeration | 새 state가 아니라 RAPI search compiler |
| Cycle20 anti-unification | 반복오차에서 rule 후보 축소 | missing term selector를 가장하지 않고 complete refinement 유지 |
| POPPI learning from failures | 실패로 search space 제거 | sound constraint가 있을 때만 추가 pruning |
| OPUS/subgroup search | optimistic subtree pruning | next-choice NLL와 GLIM ownership 문턱에 맞춘 bound |
| boosted relation law | Boolean feature gain search | 그 실패 feature family를 재실행하지 않음; RAPI certificate만 대상 |

따라서 이 search bound를 별도 GLIM 알고리즘이나 성능원리로 승격하지 않는다. RAPI의 구조
Credit을 계산 가능하게 만들기 위한 compiler일 뿐이다.

## 여섯 메커니즘 영향

```text
State/Write/Compose/Read/LegalOutput:
  Cycle84와 동일.

Credit:
  certificate generate-score-promote/delete에 admissible subtree pruning과
  exhaustiveness certificate가 추가됨.
```

RAPI의 paper mechanism과 Credit 정의는 유지되며 search의 무작정 전수열거는 제거됐다.

## READY 판정

```text
맞음:
  RAPI certificate refinement에는 sound support/NLL/MDL optimistic bound가 존재한다.
  통과 불가능한 subtree를 false negative 없이 제거할 수 있다.

틀림:
  이 식만으로 natural 1M search가 실용적이라고 확정하는 주장.
  pruning compiler를 새 predictive-state라고 부르는 주장.

미확인:
  실제 GLIM natural support에서 visited candidate와 grounding 수가 허용 범위로 줄어드는가.
```

판정:

```text
NEEDS_EVIDENCE__SEARCH_IS_ADMISSIBLY_PRUNABLE_BUT_NATURAL_PRUNING_RATIO_AND_CERTIFICATE_REMAIN_UNKNOWN
```

Cycle84의 `search bound 없음`은 `sound bound는 생겼으나 자연 실용성 미확인`으로 좁아졌다.
남은 핵심은 자연자료에서 사전문턱을 넘을 수 있는 closed certificate 하나의 구조증거다.
코드·학습·GPU는 계속 금지한다.
