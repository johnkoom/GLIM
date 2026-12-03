# GLIM4-P 연속탐색 Cycle 82 — 가역 술어발명 합성

작성일: 2026-08-29  
후보명: `GLIM4-P/RAPI` — Reversible Autoencoding Predicate Induction  
상태: `NONISOMORPHIC_PAPER_CANDIDATE__NEEDS_NATURAL_ORACLE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
활성 GOAL:
  GLIM의 문자-비트 직접치환과 합법 실행·조립이 소실되지 않은 채,
  동적 의미·문맥 관계를 학습·보존·선택 읽기하는 일반 예측기관.

현재 병목:
  raw GLIM occurrence에서 latent predicate의 argument/scope와 inverse query를 함께 만들기.

직접 메커니즘:
  invented predicate마다 raw GLIM base fact에서 올라오는 encoder clause와
  base fact로 돌아가는 decoder clause를 쌍으로 학습하고, 그 위에 causal clause를 학습한다.

직접 측정값:
  nonlocal predicate mass, incremental BPC, raw-leaf necessity, reconstruction,
  TRUE/SHUFFLE/TOKEN description length와 loss, rule/ledger bytes.

우회 방지:
  관계 분류·응용과제가 아니라 동일 natural next-choice loss만 다룬다.
```

## 독립 문헌 조각과 성공 원인

### 1. Apperception Engine

관측되지 않은 predicate, object, binary relation, causal law를 whole-trace unity 아래 공동 발명한다.
따라서 fixed-edge refinement를 넘어서는 relation birth가 실제로 가능하다.

근거: https://arxiv.org/abs/1910.02227

한계는 이미 ground atom/type가 주어지고, 300 bits 미만 결정론 문제에서도 GB급 search라는 점이다.

### 2. Auto-encoding Logic Programs(ALPs)

vector autoencoder 대신 first-order encoder/decoder logic program을 함께 학습한다.

```text
KB --E--> latent predicates --D--> reconstructed KB
```

latent predicate의 argument는 connected body의 공유 변수에서 선택되고, decoder가 원 relation을
복원한다. 즉 새 predicate가 이름뿐인 hidden symbol이 아니라 원 relation으로 되돌아가는
실행 정의를 가진다.

근거: https://www.ijcai.org/proceedings/2019/0842.pdf

한계는 이미 relation/entity가 주어진 KB에서 시작하고 exact search는 가장 작은 문제 외에는
불가능해 large-neighbourhood search를 썼다는 점이다.

### 3. POPPI / learning from failures

실패한 logic hypothesis에서 sound redundancy constraint를 만들어 이후 hypothesis space를
제거하고, metarule이나 invented predicate의 arity/type를 미리 지정하지 않고 술어를 발명한다.

근거: https://arxiv.org/pdf/2104.14426

한계는 여전히 `(B,E+,E-,H)`와 language bias, predicate declarations, hypothesis constraints가
필요하며 complete/consistent structured task를 대상으로 한다는 점이다.

### 4. N-Gram Machine / large ledger

큰 indexed symbolic ledger와 작은 controller가 exact multi-hop join을 수행할 수 있다는 공학
선례를 제공한다. 그러나 자연 schema와 query는 annotation 및 neural controller가 만들었다.

## 새 GLIM-native unity

Apperception의 spatial/conceptual unity를 문자 stream에 그대로 옮기면 자명한 연결성으로
퇴화한다. RAPI는 다음 다섯 조건을 unity로 사용한다.

```text
Grounding unity:
  모든 latent fact는 GLIM-C base atom까지 내려가는 encoder proof를 가진다.

Reconstruction unity:
  latent predicate의 decoder가 해당 base relation을 복원하며,
  predicate 삭제 시 적어도 하나의 복원이 실제로 사라진다.

Predictive unity:
  같은 clause가 서로 다른 문서와 두 개 이상의 legal decision site에서
  prequential next-choice loss를 낮춘다.

Relational unity:
  clause body의 변수-incidence graph가 연결되어야 한다.

Canonical ownership unity:
  whole-code lexical alias가 아니라 proper subset의 HAS_PART/choice fact를 재사용하고,
  TRUE의 two-part code와 loss가 matched SHUFFLE/TOKEN보다 작아야 한다.
```

첫 두 조건이 predicate grounding과 inverse query를 묶는다. 세 번째가 단순 symbolic
autoencoder를 predictor로 바꾼다. 마지막 두 조건이 disconnected coincidence와 lexical
ledger를 막는다.

## 상태대수

### State

```text
Theta = (E, D, H, w)
  E: raw base atom -> latent predicate encoder clauses
  D: latent predicate -> raw base atom decoder clauses
  H: latent predicate 사이의 static/causal clauses
  w: proof weight 또는 count parameter

S_t = (Theta, M_t, g_t)
  M_t: occurrence-addressed exact fact/proof ledger
  g_t: GLIM-C legal grammar state
```

`Theta`는 공유 rule bank이고 `M_t`는 큰 장부다. 파라미터와 장부 비용을 합산하지 않고 각각
보고한다.

### Write(address,value)

GLIM-C가 완결한 occurrence `o_t`를 객체로 삼아 외부 parser 없이 다음 base fact를 기록한다.

```text
Occurrence(o_t), Before(o_i,o_t), Boundary(o_t),
HasPart(o_t,phase,index,value), Choice(o_t,phase,index,value)
```

`E`의 connected clause가 성립하면 latent fact `p(o_i,...,o_t)`를 그 occurrence tuple 주소에
materialize한다. 같은 값이라도 tuple이 다르면 별도 address다.

### Compose

학습된 `Theta`를 고정한 inference에서

```text
Compose(S_A,S_B)
  = LFP_Theta(M_A disjoint-union Shift(M_B) union Boundary(A,B))
```

로 정의한다. Datalog least fixed point가 유일하고 monotone이면 node renaming을 제외하고
결합적이다. `Theta` 자체의 온라인 재학습은 Compose에 넣지 않고 train/inference를 분리한다.

### Read(query,state)

현재 GLIM-C 상태에서 각 legal branch `b`를 ground query로 만든다.

```text
q_b = NextChoice(current_occurrence, phase, index, b)
Z_b = sum_{proof p derives q_b} weight(p)
P(b|S_t) = Z_b / sum_{c in Legal(g_t)} Z_c
```

proof는 `H`의 causal clause와 `D`의 inverse grounding을 통과한다. similarity, Q/K, embedding,
top-k vector read를 쓰지 않는다.

### Credit

```text
L = prequential_NLL
  + lambda_rec * reconstruction_error(D(E(base)), base)
  + lambda_mdl * DL(E,D,H,w)
  + lambda_ledger * bytes(M)
```

generate-test-constrain으로 실패 hypothesis의 일반화·특수화를 제거한다. 새 predicate는
unity 다섯 조건을 모두 만족할 때만 background knowledge로 승격한다.

### LegalOutput

GLIM-C `Legal(g_t)`만 score하고 강제전이는 확률 1, illegal branch는 0으로 둔다. 한 글자의
확률은 choice chain의 곱이며 전체 질량을 1로 감사한다.

## 합성·구별 반례

```text
합성:
  fixed Theta에서 Saturate(Saturate(A+B)+C)
  = Saturate(A+Saturate(B+C))
  이어야 한다. beam/top-k pruning은 첫 관문에서 금지한다.

구별:
  같은 surface suffix지만 앞 occurrence relation이 다른 A,B를 만들고,
  P(next|A) != P(next|B)일 때 relation fact 삭제·argument swap이
  해당 q_b proof와 probability를 바꿔야 한다.

left inverse:
  decoder가 복원한 base atom의 raw leaf를 flip하면 encoder fact와
  downstream proof가 함께 사라져야 한다.
```

## 과거 실패사 비동형 감사

| 계열 | 같은 부분 | RAPI의 비동형 상태 불변량 |
|---|---|---|
| CBPD | occurrence proof DAG, legal proof read | 고정 Bind/Join skeleton이 아니라 arity·argument까지 invented predicate와 paired decoder가 학습됨 |
| program search | clause hypothesis search | 모든 latent symbol에 raw grounding과 inverse reconstruction certificate가 필수 |
| formal concept/two-sided context | shared incidence | context equality가 아니라 executable encoder/decoder+causal clause가 state |
| exact ledger | occurrence fact 보존 | 미관측 relation은 shared rule만 생성하며 per-context exception은 parameter로 승격 불가 |
| vector memory | weighted relation selection | relation instance가 occurrence tuple과 proof로 분리 보존됨 |

새 불변량 한 문장:

> `RAPI state는 raw GLIM fact와 양방향 실행증명을 가진 invented relational vocabulary 및 그
> vocabulary의 causal law를 보존한다.`

이는 CBPD의 fixed relation template나 RCR의 fixed-edge color와 동형이 아니다.

## 즉사 환원선

- encoder가 full codeword equality만 쓰면 TOKEN table이다.
- latent fact 하나가 occurrence 하나만 복원하면 renamed ledger row다.
- predictive unity 없이 reconstruction만 좋으면 ALPs/grammar compressor다.
- current query를 neural policy가 만들면 의미기관은 vector controller다.
- disconnected body나 per-document predicate를 허용하면 exception ledger다.
- proof approximation이 Compose/causality를 깨면 형식관문 실패다.

## 근본·형식·공학 카드

- 근본 구조: GLIM-C의 choice, HAS_PART, boundary, legal execution이 유일한 base ontology다.
- 형식 계약: encoder proof, decoder reconstruction, fixed-theory LFP Compose, legal mass를 감사한다.
- 공학 경로: 작은 `Theta`+큰 indexed bit ledger `M`; parameter 감소는 가능하나 total bytes와 불규칙 join 비용은 별도다.
- generic 부분: ILP, Datalog, program synthesis, indexed ledger.
- GLIM 고유분: proper-part rule의 TRUE code length/NLL가 SHUFFLE/TOKEN보다 작을 때만 인정한다.
- 미확인 주장: 이 소유분이 nonlocal 자연예측에서 `>=0.03 BPC`, 적용질량 `>=5%`인가.

## 현재 자연증거와 READY 판정

기존 권위 결과는 강한 local GLIM ownership은 보이지만 nonlocal relation ownership은 보이지
않는다.

```text
LCC local TRUE margin:          +0.085248 / +0.107285 BPC
fragment graph nonlocal:        +0.009771 / +0.012238 BPC
reusable relation law:          +0.002122 choice-BPC
CBPD natural proof:             0.000000 BPC, mass 0%
```

따라서 RAPI는 여섯 메커니즘과 비동형 상태 불변량까지 생겼지만 다음 oracle이 비어 있다.

```text
동일 train-only natural corpus에서 paired latent predicate >= 1
nonlocal proof mass >= 5%
local fixed base 대비 >= 0.05 BPC
TRUE - SHUFFLE >= 0.03 BPC
TRUE - TOKEN >= 0.03 BPC
raw-leaf necessity >= 80%
```

## 판정

`NEEDS_EVIDENCE__RAPI_HAS_MECHANISM_BUT_NO_NATURAL_FAR_ORACLE`.

Cycle 81의 막연한 `unity`는 raw grounding, inverse reconstruction, cross-document prediction,
connected variables, matched canonical ownership의 다섯 식으로 구체화됐다. 이는 목표를 실제로
전진시킨 비동형 종이 후보다. 그러나 기존 자연증거가 등록선 아래이므로 아직
`READY_FOR_APPROVAL`로 올리지 않고 코드·학습·GPU를 금지한다.
