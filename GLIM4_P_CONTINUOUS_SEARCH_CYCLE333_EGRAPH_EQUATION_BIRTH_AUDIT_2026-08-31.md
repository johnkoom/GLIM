# GLIM4-P 연속탐색 Cycle 333 — e-graph 관계식 출생 감사

날짜: 2026-08-31  
판정: `NO_NEW_HYPOTHESIS__EGRAPH_PRESERVES_SUPPLIED_EQUALITIES_BUT_RAW_NEXT_LOSS_CANNOT_BIRTH_SOUND_RELATION_EQUATIONS`  
실행: 새 코드 0회, 학습 0회, CPU/GPU 실험 0회  
재개 뒤 동일 blocker 감사: `1 / 3`

## 1. 활성 GOAL 카드

```text
목표:
  한글 글자의 canonical C/J/T 실행비트가 끝까지 남으면서, 말뭉치 관계를 쓰고 합성하고
  현재 질의로 선택 읽는 GLIM 고유 일반 predictor를 찾는다.

현재 병목:
  raw GLIM source와 query가 같은 relation route를 만드는 shared law P가 없다.

이번 증거원:
  벡터 대신 관계식·동치류·변수 binding 자체를 저장하는 e-graph가 P를 자생시킬 수 있는가.

직접 판정값:
  State/Write/Compose/Read/Credit/LegalOutput, equation oracle 유무, corpus 성장량,
  TRUE 대 SHUFFLE/TOKEN 귀속 가능성.
```

## 2. 새 양성 — 관계식이 주어졌다면 비벡터 보존·합성은 가능

Tiurin, Ghica, Hu의 2025/2026 *Categorical E-Graphs for Lambda Calculi*는 e-class가 rewrite
rule 아래 동치인 term들을 공유하고, hierarchical hypergraph와 DPO rewriting으로 variable binding까지
다루는 구체적 비벡터 구조를 제시한다.

- https://arxiv.org/abs/2505.00807

따라서 `관계식과 term language가 이미 주어졌는데 벡터 없이는 binding을 보존할 수 없다`는 강한
명제는 틀리다. e-graph는 supplied equality의 congruence closure, 비파괴적 rewrite, e-matching을
제공한다.

Ruler는 rewrite rule 자체도 추론하지만 입력으로 target grammar와 interpreter를 요구한다. 즉
후보 term들이 같은 의미인지 판정하는 외부 semantics oracle이 먼저 있다.

- https://arxiv.org/abs/2108.10436

## 3. GLIM에 대입한 가장 강한 종이 후보

```text
Term(c_i):
  canonical C(cho_i, jung_i, jong_i, legal-choice-path_i, boundary_i)

State:
  term/e-class/hierarchical-hypergraph + branch count + GLIM-C compiler state.

Write(address,value):
  현재 context term과 observed legal branch를 넣고, 증명된 equation의 양쪽을 같은 e-class로 merge.

Compose(S_A,S_B):
  e-graph union, boundary term 연결, congruence rebuild.

Read(query,state):
  query term을 e-match해 같은 e-class의 branch posterior를 읽음.

Credit:
  equation을 추가했을 때 heldout legal next-choice log loss와 description length 변화.

LegalOutput:
  GLIM-C forced branch와 exact terminal normalization을 그대로 사용.
```

이 구조는 관계식이 참일 때는 주소와 값을 평균 벡터로 섞지 않는다. 그러나 핵심 `Write`의
`증명된 equation`을 raw 말뭉치에서 만드는 법이 비어 있다.

## 4. equation birth 사분기

| equation 출처 | 실제로 얻는 것 | 환원 |
|---|---|---|
| canonical GLIM 실행 결과가 같은 term | 동일 글자의 합법 compiler 정규화 | GLIM-C, 새 의미관계 없음 |
| empirical future 분포가 같은 history | 표본 suffix별 predictive equivalence | CTW/CSSR/right-congruence 장부 |
| 의미·역할이 같은 expression | parser, schema, label, interpreter 필요 | supplied semantic oracle |
| next-loss로 rewrite를 search | approximate equation 후보 열거와 검증 | RAPI/program synthesis/MDL search |
| 증명 전 occurrence를 전부 분리 | 정확 evidence 보존 | corpus-growing ledger, selector 미해결 |

canonical GLIM full code는 닫힌 글자집합에서 token ID와 전단사다. proper-part term만 merge하면 서로
다른 미래분포를 가진 글자가 같은 class에 들어가 lexical residual이 필요하다. full term을 유지하면
TOKEN도 같은 e-graph를 만들 수 있다. 따라서 e-class 저장법 자체는 `P`가 아니다.

## 5. 여섯 메커니즘 판정

| 항목 | e-graph가 주는 것 | 현재 GOAL의 결손 |
|---|---|---|
| State | explicit term equivalence와 binding | equation이 주어졌을 때만 유효 |
| Write | add/merge/rebuild | raw next-loss가 sound merge를 식별하지 못함 |
| Compose | supplied congruence 아래 graph composition | graph 크기가 history/rule instance와 함께 성장 |
| Read | e-match와 extraction | query term과 relation equation이 먼저 필요 |
| Credit | 기본 e-graph에는 없음 | NLL을 쓰면 approximate quotient/program search |
| LegalOutput | GLIM-C로 exact 가능 | relation law 출생과 독립 |

active automata 학습도 membership/equivalence query와 counterexample teacher를 사용하고, NeSyA도
propositional temporal specification과 neural perception을 결합한다. 저장형식은 비벡터일 수 있지만
relation algebra를 raw next-choice만으로 낳는 해법은 아니다.

- https://arxiv.org/abs/2504.16624
- https://arxiv.org/abs/2412.07331

## 6. 독립 교차검증

Svete et al.의 n-gram 학습 실험은 arbitrary next-symbol table에서는 고전 count estimator가
Transformer보다 낫고, shared-parameter n-gram에서는 Transformer가 더 낫다고 보고한다. 이는 현재
선택지가 `큰 literal 장부`와 `실제 shared law`로 갈린다는 내부 결론과 맞는다.

- https://openreview.net/forum?id=R5Aa4TS9jm

Badger의 2026 memory 연구는 causal next-token objective만으로 압축 memory의 입력정보 보존이 약하며,
reconstruction/copy objective를 함께 쓰면 좋아진다고 보고한다. 그러나 구현은 memory embedding과
encoder-decoder이고, copy delimiter와 별도 objective가 relation equation이나 raw GLIM query를 만들지는
않는다.

- https://arxiv.org/abs/2602.13466

## 7. 실패사 비중복·환원 감사

```text
새 양성:
  supplied equality와 variable binding을 비벡터 hierarchical hypergraph로 exact 보존 가능.

가장 가까운 과거 계열:
  Cycle20 anti-unification, Cycle82~86 RAPI, Cycle298~301 predictive congruence/CEGAR/interpolation,
  Cycle316 predictive syntactic congruence, Cycle331 automata teacher input.

비동형 차이:
  variable binding을 e-class와 DPO rewrite 안에 명시적으로 유지한다.

같은 최종 실패 원인:
  raw natural next-choice는 sound semantic equation, rewrite interpreter, query term을 제공하지 않는다.
  이를 학습시키는 순간 predictive quotient, occurrence ledger, supplied schema, vector body,
  또는 봉인된 program search 중 하나로 돌아간다.
```

따라서 e-graph 구현이나 자연 1M 실험은 `BLOCKED_NO_MECHANISM`이다. HCTW 1M 봉인 실패와
10M·50M·100M 금지도 변하지 않는다.

## 8. 최종 판정

```text
맞음:
  관계식과 interpreter가 주어졌다면 비벡터 e-graph가 equality와 binding을 exact 보존·질의할 수 있다.

틀림:
  e-graph가 raw GLIM 말뭉치에서 semantic relation equation을 스스로 낳는다.
  관계 저장형식을 바꾸면 shared law P의 출생 문제가 사라진다.

미확인:
  외부 schema 없이 raw GLIM proper-part가 sound equation witness를 자연 token 질량 5% 이상에서
  제공하고 TRUE가 matched controls보다 0.03 BPC 이상 이기는 법칙의 존재.

현재 판정:
  NO_NEW_HYPOTHESIS.
  재개된 GOAL의 같은 blocker 1/3이므로 runtime GOAL은 active로 유지한다.
```

