# GLIM4-P 연속탐색 Cycle 120 — 연결어미 관계기억의 RCR·stack·정렬 환원

작성일: 2026-08-29  
판정: `SCOPE_SEED_SURVIVES__CONTENT_READ_REDUCTIONS_REMAIN`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 출발점

Cycle119의 새 양성은 보존한다.

```text
연결어미 occurrence
  -> 잠재 relation type Z
  -> 선행절 종료주소 o
  -> 후행절 query 방향
```

이는 case-particle AIA의 scope 병목을 줄인다. 이번 감사는 이 seed에 기존 비벡터 기억연산을
붙이면 일반 content Read가 생기는지 검사한다.

## 1. Relational Color Refinement

연결어미가 만든 노드를 시간순 절 occurrence, edge를 `Z`로 두면 raw parser 없이 관측되는
그래프는 우선

```text
clause_1 -Z1-> clause_2 -Z2-> clause_3 ...
```

인 라벨 경로다. 이 경로에서 RCR round `r`의 색은 반경 `r`의 typed clause context와 같다.
따라서 successor count까지 붙이면 clause-level n-gram/context tree다.

비경로 edge를 추가하려면 coreference, predicate attachment, exact repeated entity 중 하나가
필요하다. 앞 둘은 다시 missing predicate/query이고, 마지막은 TOKEN에서도 같은 equality
ledger다. Cycle80의 `edge type 없음`은 일부 해결됐지만 `새 graph topology 없음`이 남는다.

## 2. 관계-고정 두 축 원문장부

각 사건을 `(Z, antecedent raw GLIM A, consequent raw GLIM B)`로 저장하고 현재 `(Z,A,B_prefix)`와
가까운 과거행의 follower를 읽는 방식을 검사했다.

```text
exact A/B_prefix match -> Infini-gram을 relation bucket으로 나눈 exact ledger
bag overlap            -> document-usage vote
edit/subsequence match -> alignment cost가 실제 selector
learned match cost     -> distance table/program 또는 dense metric
```

연결어미 anchor는 episode boundary와 후보군은 줄이지만, 같은 `Z` 안에서 어느 다른 내용행을
현재 문맥에 대입할지는 정하지 않는다. 따라서 Cycle66/75의 query 문제를 닫지 못한다.

## 3. 실제 연결어미 기반 stack/operator precedence

임의 jong/phase를 PUSH/POP으로 쓴 GAST와 달리, 실제 연결어미를 shift/reduce operator로 쓰는
weighted pushdown/operator-precedence state는 구조적으로 타당하다. weighted pushdown 자체의
효율적 동적계획법도 존재한다.

- https://aclanthology.org/2022.emnlp-main.656/
- https://doi.org/10.1016/j.ic.2020.104658

그러나 stack frame에 `Z`만 쓰면 Cycle108의 Z-only feature다. 선행절 exact bits를 쓰면 큰
runtime ledger지만 현재 branch로 바꾸는 Read 법칙이 없다. 내용을 공유규칙으로 바꾸면 다시
latent grammar/anti-unification/program search다. stack은 보존 위치를 주지만 content transform을
발명하지 않는다.

## 4. 기존 1M 산출물의 재사용 감사

기존 `glim4_p_aia_rapi_1m_results.json`의 상위 suffix 후보에는 `면`, `다면`, `면서`, `하면`이
있었다. 즉 연결어미 표면은 frozen 1M에도 실제로 잡혔다.

하지만 기존 pair search는 길이가 같은 suffix를 coda-dominance와 미래분포만으로 짝지어
`면서/하게`, `서는/다면` 같은 거짓 pair를 만들었다. `면/으면`, `니/으니`처럼 한 symbol 삽입으로
연결되는 생산적 pair는 시험하지 않았다. 기존 `+0.000886 BPC`를 연결어미 stack의 결과로
재해석할 수 없다.

raw에서 올바른 pair를 찾는 유한 연산은 만들 수 있다.

```text
서로 다른 suffix root 둘 이상에서 반복되는 단일 GLIM-symbol 삽입 e를 찾고,
C(coda)와 e의 결합이 variant reconstruction을 만들며,
두 variant의 future law가 같은 pair만 승격한다.
```

이는 Cycle25의 missing edit-pair selector를 일부 해결하는 새 local grounding 연산이다. 그러나
pair discovery를 고쳐도 일반 content Read가 자동으로 생기지는 않는다.

## 여섯 메커니즘 감사

| 항목 | 현재 판정 |
|---|---|
| State | connector relation stack/ledger는 정의 가능 |
| Write | Z·절경계·후행방향은 raw에서 공동 생성 가능 |
| Compose | typed path 또는 fixed operator stack 합성 가능 |
| Read | Z-only는 약하고 content-conditioned selector는 미정 |
| Credit | legal next-choice NLL/MDL/inside-outside 가능 |
| LegalOutput | GLIM-C로 가능 |

## 근본·형식·공학 카드

```text
근본:
  canonical coda proper-part와 반복 insertion law가 connector operator를 raw에서 자생시킨다.

형식:
  typed path refinement는 context tree와 동형이고, stack은 content Read를 대신하지 않는다.

공학:
  operator bank parameter는 작게 만들 수 있다. exact clause ledger 총비용과 alignment query는
  corpus에 따라 커진다.

GLIM 고유분:
  unseen stem에서도 coda-conditioned insertion pair를 복원하는 부분.

generic 부분:
  RCR, pushdown/operator-precedence, exact/edit retrieval, count/MDL.
```

## 판정

```text
맞음:
  연결어미는 기존에 없던 자연 relation edge type과 방향을 준다.
  반복 single-symbol insertion은 기존 AIA의 거짓 pair 문제를 직접 고친다.

틀림:
  이 edge를 RCR·stack·edit ledger에 넣기만 하면 일반 의미 content Read가 생긴다.

남은 단일 조건:
  같은 connector occurrence가 선행절 내용에서 현재 legal query로 보내는
  재사용 가능한 비벡터 transform을 raw next-loss로 식별해야 한다.
```

따라서 연결어미 grounding은 버리지 않지만, RCR·stack·정렬을 붙인 실험은 아직 열지 않는다.

