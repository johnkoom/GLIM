# GLIM4-P 연속탐색 Cycle 268 — Skolem witness provenance와 identity 경계

작성일: 2026-08-30  
상태: `NEW_SKOLEM_PROVENANCE_BOUND__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 잃지 않은 채,
  말뭉치의 동적 의미·문맥 관계를 학습·보존·선택 읽는 GLIM 고유 general predictor를 찾는다.

현재 미해결 병목:
  exact key/join은 이미 저장되고 ground된 entity만 읽는다.
  raw evidence가 암시하지만 직접 이름 붙이지 않은 relation/object를 생성하고 다시 읽는 법이 없다.

후보가 병목을 바꾸는 직접 메커니즘:
  TGD rule과 grounded frontier tuple에서 Skolem term을 만들고, 그 term을 새 witness의
  vectorless construction address로 쓰는 SWC(Skolem Witness Closure).

직접 측정값:
  generated witness의 raw grounding·later re-identification, finite closure, Compose equality,
  natural nonlocal mass/BPC, TRUE/SHUFFLE/TOKEN description length, total proof/index bytes.

성공 시 달라지는 것:
  stored-row lookup을 넘어, rule이 요구한 미관측 관계 객체를 deterministic하게 생성·재호출한다.

범위 우회 방지:
  data exchange 응용이 아니라 GLIM-P의 relation birth, address, Compose, Read 조건만 감사한다.
```

## 1. 문헌의 실제 양성 — existential fact를 vector 없이 생성한다

TGD는 대략 다음 형식이다.

`forall x: phi(x) -> exists y: psi(x,y)`

chase는 body `phi`의 match를 찾으면 existential `y` 자리에 fresh labeled null을 만들고 head fact를 추가한다.
Skolemization하면 witness를 임의 숫자가 아니라 다음 constructor term으로 둘 수 있다.

`w = f_(sigma,j)(frontier_tuple)`

여기서 `sigma`는 rule, `j`는 그 rule의 existential slot, `frontier_tuple`은 body와 head가 공유하는 grounded
argument다. 그러면 같은 rule과 같은 frontier는 source와 later query 양쪽에서 같은 term을 재생성할 수 있다.

이는 진짜 조건부 양성이다.

- dense vector·similarity 없이 새 relational witness를 만든다.
- address와 content를 rule-constructor provenance로 분리한다.
- fixed positive rule closure는 monotone하고 idempotent다.
- terminating class에서는 finite universal solution을 만들 수 있다.

즉 `existing target lookup`뿐이던 Cycle267보다 연산은 비동형이다.

## 2. pure-TGD closure의 합성 양성

fixed Skolem TGD rule set `Sigma`의 least closure를 `C_Sigma(D)`라 하자. rules가 positive이고 같은
constructor naming을 쓰면 closure operator의 monotonicity와 idempotence 때문에

`C_Sigma(C_Sigma(A) union C_Sigma(B)) = C_Sigma(A union B)`

가 성립한다. A와 B를 따로 포화한 뒤 union하고 cross-segment rule만 다시 fire해도 전체를 처음부터
포화한 것과 같은 least model에 도달한다. 이는 RAPI의 fixed-theory LFP Compose와 같은 강한 형식 양성이다.

하지만 이 식은 다음을 전제로 한다.

1. `Sigma`가 segment 밖에서 고정돼 있다.
2. source base atom과 frontier grounding이 정확하다.
3. Skolem constructor가 rule syntax와 argument order를 공유한다.
4. chase가 finite이거나 query에 필요한 finite representation이 있다.

general TGDs의 chase는 끝나지 않을 수 있다. guarded/weakly guarded 계열은 무한 chase에서도 query answering을
decidable하게 만들 수 있지만, finite state를 자동 보장하지 않는다. TGD와 EGD를 함께 허용하면 일반 query
reasoning은 undecidable해질 수 있어 강한 syntactic/semantic 제한이 필요하다.

## 3. Skolem address는 real entity identity가 아니다

labeled null `f_sigma(a)`는 “rule sigma가 a에 대해 요구한 어떤 존재”를 나타낸다. 특정 현실 entity의 이름이 아니다.
data-exchange universal solution도 가능한 모든 completion을 대표하며, core의 유일성은 pointwise name이 아니라
isomorphism까지다.

### 동일 entity 과분할 반례

```text
sigma1: P(x) -> exists y R(x,y)
sigma2: Q(x) -> exists y R(x,y)
P(a), Q(a)
```

Skolem chase는 `f1(a)`와 `f2(a)`를 서로 다른 witness로 만든다. 현실에서 둘이 같은 entity여도 rule syntax만으로는
알 수 없다.

### EGD merge 반례

`R(x,y1) and R(x,y2) -> y1=y2`라는 EGD/key를 추가하면 두 witness가 나중에 merge될 수 있다. concrete constant
`b`가 관측되면 `f1(a)=b`로 치환될 수도 있다. 서로 다른 constants를 같게 해야 하면 chase가 실패한다.

따라서 Skolem term은 stable **derivation address**이지 stable **semantic point address**가 아니다. EGD·core
minimization·later entity evidence가 들어오면 초기 representative가 사라지거나 alias가 된다. permanent point ID를
보존하려면 모든 alias/provenance를 남기는 equality ledger가 필요하고, 올바른 merge cue의 탄생은 Cycle41·227의
미해결 문제로 돌아간다.

## 4. raw GLIM 환원

chase 논문이 받는 입력은 이미 relation symbol, argument role, source/target schema, TGD/EGD, grounded constants다.
raw GLIM이 직접 주는 것은 character/choice occurrence, order/boundary, C/J/T provenance, legal state다.

`Person(a)`, `WorksFor(a,c)`, rule `WorksFor(x,c)->exists y ManagedBy(c,y)` 같은 atom/rule은 GLIM bit에서
자동으로 나오지 않는다. 가능한 공급원은 다음과 같다.

| 공급법 | 환원 |
|---|---|
| 외부 ontology/parser/entity linker | supplied schema |
| exact literal과 고정 template | pattern/table transducer |
| 모든 clause/program search | Apperception/RAPI |
| next-loss로 latent atom/rule 학습 | predictive quotient 또는 program induction |
| rule마다 fresh witness를 무조건 생성 | renamed proof/exception ledger |

Cycle81 Apperception은 이미 latent predicate·object·relation의 abductive invention을 보였다. 하지만 ground atoms,
결정론적 short trace, GB급 search에 의존했고 raw GLIM scope와 query grounding이 막혔다. Cycle82 RAPI는 paired
encoder/decoder와 fixed-theory LFP Compose까지 정의했으나 natural far oracle과 feasible search가 없었다.

SWC가 새로 더한 것은 existential slot의 **constructor provenance address**다. 이것은 object invention의 naming을
정확히 만들지만, rule/body predicate를 raw corpus에서 낳는 기존 blocker는 바꾸지 않는다.

## 5. SWC 여섯 메커니즘 감사

### State

fixed/learned TGD·EGD theory `Sigma`, raw base-fact ledger `D`, generated Skolem fact/provenance DAG,
equality classes와 exception/failure records, indexes, GLIM-C legal state. theory가 작아도 fact/proof state는 data와
함께 증가하며 chase가 무한일 수 있다.

### Write(address, value)

ground body match에서 `f_(sigma,j)(frontier)`를 address로 만들어 head facts를 쓴다. supplied atoms/rules에서는 exact다.
raw GLIM에서는 predicate scope, entity argument, relation role, rule identity가 없어 Write 이전 단계가 닫히지 않는다.

### Compose(S_A, S_B)

fixed pure TGDs와 deterministic constructors에서는 closure equation이 성립한다. EGD/key가 cross-segment witness를
merge하거나 conflict시키면 old point addresses는 안정적이지 않으며 equality/provenance closure를 다시 계산해야 한다.
learned theory 자체가 A와 B에서 달라지면 segment Compose가 아니다.

### Read(query, state)

query가 같은 rule와 frontier tuple을 ground하면 Skolem term을 direct address로 재생성할 수 있다. 그러나 later raw
mention이 real entity를 가리킬 때 그 mention과 labeled null의 equality는 별도 entity-resolution evidence가 필요하다.
null identity를 직접 답으로 내는 것은 certain real-world answer가 아니다.

### Credit

next-choice NLL과 MDL은 rule이 관측 예측에 유용한지 점수화할 수 있다. 하지만 관측 output에 닿지 않는 existential
witness의 수·identity를 식별하지 못한다. 같은 visible facts를 내면서 unreachable witness를 더 만든 여러 theory는
observationally equivalent하다. shortest theory 선택은 압축 규칙이지 semantic truth certificate가 아니다.

### LegalOutput

entailment/count를 GLIM-C legal branches에 투영하면 illegal=0, forced=1, choice mass=1을 보장할 수 있다. 조건부 통과다.

### 판정

fixed structured ontology 안에서는 `State/Write/Compose/Read`가 상당 부분 닫힌다. raw GLIM general predictor에서는
base grounding과 rule induction, real-entity re-identification, probabilistic Credit가 닫히지 않는다.

## 6. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  relation instance를 평균 state에 섞지 않고 address와 proof/value를 분리 보존한다.

검증된 성공원리 B:
  fixed monotone rules의 least closure는 exact Compose와 selective symbolic Read를 제공한다.

사용하는 GLIM 근본 구조:
  raw value leaf, occurrence/boundary, legal choice/output에 GLIM-C를 쓴다.
  semantic predicate·existential role은 GLIM 구조가 직접 제공하지 않는다.

형식 계약:
  same rule/frontier -> same constructor term, closure equation, chase termination/finite representation,
  EGD conflict와 null alias를 숨기지 않기, legal probability mass 1.

공학 경로:
  작은 shared rule bank와 indexed proof DAG로 learned parameter는 줄일 수 있다.
  total fact/proof/index/equality bytes, chase expansion, irregular join latency를 모두 센다.

generic 부분:
  TGD/EGD, chase, Skolemization, universal solution, core, conjunctive query.

GLIM 고유분:
  proper C/J/T base facts가 rule/frontier description을 controls보다 짧고 재사용 가능하게 만드는 부분만 인정한다.

미확인:
  natural nonlocal mass >=5%, TRUE ownership >=0.03 BPC, finite feasible closure와 real-entity read.
```

## 7. matched TRUE/SHUFFLE/TOKEN

세 arm에 같은 grounded relation atoms, `Sigma`, constructor policy, chase/index/proof budget을 주면 동일한 witness와
query answers를 만든다. 이는 generic logic executor의 양성이다.

TRUE 소유권은 raw canonical proper-part가 external parser 없이 reusable rule body/frontier를 더 짧게 만들고,
`TRUE−max(SHUFFLE,TOKEN) ≥0.03 BPC`, natural nonlocal mass `≥5%`, 더 낮은 total description/search cost를
동시에 보일 때만 인정한다. 기존 natural far evidence는 이 선 아래다.

## 8. 최종 판정

`NEW_SKOLEM_PROVENANCE_BOUND__A_FIXED_TGD_AND_GROUNDED_FRONTIER_CAN_CONSTRUCT_A_VECTORLESS_REPLAYABLE_WITNESS_ADDRESS_AND_PURE_TGD_CLOSURE_COMPOSES__THE_WITNESS_IS_A_LABELED_NULL_IDENTIFIED_BY_DERIVATION_SYNTAX_NOT_A_REAL_ENTITY__EGD_OR_CORE_MERGING_BREAKS_POINTWISE_ADDRESS_STABILITY__RAW_GLIM_DOES_NOT_SUPPLY_OR_IDENTIFY_RELATIONAL_ATOMS_RULES_OR_FRONTIER_GROUNDING__APPERCEPTION_RAPI_BLOCKERS_REMAIN__NO_READY_CANDIDATE`

```text
맞음:
  Skolem constructor는 vector 없는 재생 가능한 derivation address다.
  fixed pure-TGD closure는 exact Compose 대수를 가진다.

틀림:
  Skolem null이 later mention의 real entity identity를 자동 제공한다.
  weak/guarded syntax가 raw GLIM relation grounding과 finite small state까지 자동 해결한다.

미확인:
  natural GLIM에서 reusable existential rule/frontier가 controls보다 짧게 태어나고 의미 있는 예측질량을 갖는가.

실행:
  코드·학습·CPU·GPU 0회. READY_FOR_APPROVAL 아님.
```

## 9. 다음 비동형 frontier — identity-free certain prediction

Skolem witness의 point identity가 불확정이어도 모든 admissible completion에서 공통으로 참인 query는 답할 수 있다.
다음에는 universal-solution/certain-answer semantics처럼 anonymous witness를 특정 entity로 고르지 않고,

`all possible witness assignments가 동의하는 next-choice constraint`

만 predictive state에 남기는 방법을 감사한다. 예를 들어 `Person(a)->exists y Parent(a,y)`에서 y의 이름은 몰라도
`HasParent(a)`는 entailed될 수 있다. 이 방식이 natural next-choice에서 nontrivial mass를 만들고 확률분포까지
확장되는지, 아니면 Boolean entailment의 희소 sidecar 또는 미래분포 predictive quotient로 환원되는지가 관문이다.
이는 witness를 생성·명명하는 Cycle268과 달리 **identity를 quotient하여 버리는 연산**이다.

## 10. 1차 출처와 내부 경계

### 1차 출처

- Fagin, Kolaitis, Miller, Popa, *Data exchange: Semantics and query answering*: https://research.ibm.com/publications/data-exchange-semantics-and-query-answering
- Fagin, Kolaitis, Popa, *Data exchange: Getting to the core*: https://research.ibm.com/publications/data-exchange-getting-to-the-core
- Calì, Gottlob, Kifer, *Taming the Infinite Chase: Query Answering under Expressive Integrity Constraints*: https://arxiv.org/abs/1212.3357
- Nash, Deutsch, Remmel, *Data Exchange, Data Integration, and Chase*: https://escholarship.org/uc/item/2ht889k5

### 내부 경계

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE41_DELAYED_PARTITION_BINDING_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE81_APPERCEPTION_LATENT_PREDICATE_INVENTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE82_REVERSIBLE_PREDICATE_INVENTION_SYNTHESIS_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE109_RESCAN_FACTOR_GRAPH_REGISTER_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE227_NATURAL_CONTENT_IDENTITY_WITNESS_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE265_EXTENSION_CONSISTENT_CANONICAL_ADDRESS_IMPOSSIBILITY_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE267_KEYED_JOIN_REPEAT_AND_DIRECTION_BOUND_2026-08-30.md`

