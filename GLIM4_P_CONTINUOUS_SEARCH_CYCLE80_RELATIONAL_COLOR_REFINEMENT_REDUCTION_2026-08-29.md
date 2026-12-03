# GLIM4-P 연속탐색 Cycle 80 — Relational Color Refinement 환원

## 활성 GOAL 카드

```text
활성 GOAL:
  GLIM bit가 vector 전처리로 사라지지 않고 동적 관계를 학습·보존·선택하는 일반 예측기관.

현재 병목:
  raw occurrence에서 predicate/address와 query가 외부 parser 없이 자생하는 비벡터 규칙.

이번 후보의 직접 메커니즘:
  occurrence·GLIM part·시간관계를 relational structure로 만들고, 이웃 tuple의 색 multiset을
  반복 해시하여 동일 관계역할의 occurrence에 같은 discrete address를 부여한다.

직접 측정값:
  nonlocal color의 자연 적용질량, local 대비 next-choice gain, TRUE/SHUFFLE/TOKEN,
  color/edge bytes와 refinement latency.

우회 방지:
  graph 분류가 아니라 raw GLIM next-choice prediction만 대상으로 한다.
```

## 새 문헌 증거

Scheidt와 Schweikardt의 Relational Color Refinement(RCR)는 graph의 1-WL color refinement를
임의 relational structure의 tuple로 확장한다.

```text
rho_0(a) = (atomic_type(a), similarity_type(a))
rho_i(a) = hash(rho_(i-1)(a), multiset{(overlap_type(a,b), rho_(i-1)(b))})
```

고정 finite relational signature에서 `O(N log N)` 구현이 가능하고, 구별력은
acyclic connected relational structure에서 들어오는 homomorphism count 및 counting을 가진
guarded first-order logic과 일치한다.

근거: https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.MFCS.2025.88

이는 dense embedding 없이 관계 이웃에서 discrete address를 자생시키는 실제 수학적 양성이다.

## GLIM 종이 후보

```text
State:
  tuple ledger D와 각 tuple의 stable RCR color.

Write(address,value):
  raw GLIM occurrence, temporal successor, canonical HAS_PART tuple을 추가하고
  refinement로 address=color를 갱신.

Compose(S_A,S_B):
  두 relational structure의 disjoint union 뒤 boundary temporal tuple을 추가하고 재정제.

Read(query,state):
  현재 tuple의 color와 같은 과거 tuple들의 legal successor count를 조회.

Credit:
  color별 successor prequential NLL로 refinement signature를 선택·중단.

LegalOutput:
  successor count를 GLIM-C legal choice tree에서 공동 정규화.
```

## 상태대수 환원

### 1. 시간 path만 넣는 경우

round `r`의 색은 방향·label을 포함한 radius-`r` neighborhood의 정규 해시다. sequence path에서는
결국 길이 `2r+1`의 exact context class이므로 n-gram/context-tree/suffix ledger와 같다.

### 2. occurrence↔GLIM-part edge를 넣는 경우

RCR의 구별력 정리 자체가 acyclic relational pattern의 homomorphism count다. 즉 색 하나는
현재 root에서 보이는 typed tree/path들의 count를 합쳐 놓은 것이다. 이는 Cycle 67의 FCG
multihop propagation 또는 CBPD의 acyclic proof template를 discrete hash로 materialize한 형태다.

### 3. 색 hash가 주는 것

hash는 긴 neighborhood signature의 이름을 짧게 바꾸지만 서로 다른 signature 수를 줄이지 않는다.
exact collision-free dictionary는 관측 tuple/color 수와 함께 커지는 장부다. 제한 bit hash는
collision superposition이고, 검증하려면 다시 원 signature ledger가 필요하다.

### 4. predicate birth

RCR은 **주어진 relation signature와 edge**에서 tuple을 구별한다. 어떤 두 occurrence 사이에
semantic relation edge를 새로 놓아야 하는지는 정하지 않는다. raw GLIM에서 주어지는 edge가
시간·동일성·초중종 part뿐이면 결과도 그 관계들의 guarded counting closure뿐이다.

## 여섯 메커니즘 판정

| 항목 | 판정 |
|---|---|
| State | exact relation graph+color ledger로 정의 가능 |
| Write | 주어진 relation tuple 기록은 가능; semantic edge birth는 없음 |
| Compose | union+boundary 재정제 가능하나 boundary에서 전역색이 바뀌어 strict local monoid 아님 |
| Read | color→successor count point query 가능 |
| Credit | depth/edge signature 선택은 가능; 새 predicate 생성 credit은 없음 |
| LegalOutput | GLIM-C로 보장 가능 |

## 근본·형식·공학 카드

- 근본 구조: canonical HAS_PART와 legal choice만 실제 GLIM 고유 입력이다.
- 형식 계약: color는 isomorphism-invariant partition이지만 원 graph를 버리는 lossless state는 아니다.
- 공학 경로: integer color/index로 learned parameter는 매우 작게 할 수 있으나 `D`와 update가 자란다.
- generic 부분: WL/RCR refinement, multiset hashing, graph neighborhood count.
- GLIM 고유분: 기존 FCG의 TRUE-control `+0.009771/+0.012238 BPC` 이상이라는 새 근거 없음.
- 미확인 주장: refinement가 canonical part 신호를 nonlocal semantic relation으로 증폭한다는 것.

## 과거 실패사 환원 카드

```text
새 핵심 연산:
  typed relational neighborhood의 collision-free color refinement.

가장 가까운 과거 계열:
  Cycle 67 Fragment Co-occurrence Graph multihop
  CBPD acyclic proof graph
  CTW/suffix exact context partition

같은 상태 불변량:
  주어진 edge를 따라 펼친 tree/path signature 또는 이를 materialize한 occurrence ledger.

실패 원인:
  edge type 자체와 현재 query가 태어나지 않으며 canonical natural ownership이 작음.

비동형 차이:
  없음. RCR 정리가 오히려 acyclic proof/counting closure임을 명시한다.
```

## 판정

`BLOCKED_REPEAT__RCR_IS_TYPED_TREE_PROOF_OR_CONTEXT_LEDGER`.

Discrete address 생성은 확인했지만 그 address는 주어진 관계의 구조동치 class일 뿐이다. GLIM
semantic predicate birth를 만들지 못한다. 코드·학습·GPU 없음. 다음 탐색은 graph refinement가
아니라 **관측되지 않은 edge type 자체를 next-loss로 발명하는 원리**로 이동한다.
