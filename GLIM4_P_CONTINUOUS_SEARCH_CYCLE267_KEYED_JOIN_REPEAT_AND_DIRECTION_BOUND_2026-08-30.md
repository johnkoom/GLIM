# GLIM4-P 연속탐색 Cycle 267 — keyed join 반복차단과 방향성 경계

작성일: 2026-08-30  
상태: `NO_NEW_HYPOTHESIS__BLOCKED_REPEAT`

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
  raw source와 later query가 같은 semantic relation row와 방향 경로를 재생성하지 못한다.

감사 후보:
  query가 target key 전체를 반복하지 않아도 anchor key에서 functional foreign-key path를 따라 읽는
  KJM(Keyed Join Machine).

직접 측정값:
  raw grounding 성공률, path ambiguity, nonlocal mass, incremental BPC,
  TRUE/SHUFFLE/TOKEN ownership, graph/index/exception 총 bytes와 lookup 비용.

범위 잠금:
  응용 QA가 아니라 natural next-choice predictor의 Write/Read 병목만 본다.
  과거 symbolic join 구현은 재실행하지 않는다.
```

## 1. 문헌에서 확인한 조건부 양성

foreign key `C[f] ⊆ P[k]`와 parent key uniqueness가 참이고 강제되면, 각 child key는 parent row를
최대 하나 가리킨다. 이를 partial function `f_i : K_{i-1} ⇀ K_i`로 보면 길이 `m`의 relation path는

`F_p = f_m ∘ ... ∘ f_2 ∘ f_1`

이다. grounded anchor `a`와 path program `p`가 주어지면 target key를 query에 다시 적지 않아도
`F_p(a)`를 index probe `m`번으로 exact read할 수 있다. dense vector나 attention은 필요 없다.

FD가 있는 join도 구조화된 relation과 constraint가 주어졌을 때 worst-case bound에 맞춘 알고리즘이 존재한다.
streaming regular-path query도 labeled graph와 user-specified path constraint가 주어지면 deterministic하게
유지할 수 있다. 따라서 **supplied typed graph 안의 vectorless navigation**은 공학적으로 맞다.

## 2. 그러나 KJM은 새 상태대수가 아니다

Cycle79 N-Gram Machine은 이미 다음을 확정했다.

```text
indexed symbolic tuple ledger
+ query program의 prefix/suffix lookup
+ 중간 변수를 공유하는 deterministic multi-hop join
```

KJM의 functional path는 그 일반 join에서 각 중간 변수의 fan-out을 `≤1`로 제한한 특수형이다.

```text
Cycle79 join:
  {y : R1(a,y)} join {z : R2(y,z)}

Cycle267 functional restriction:
  |{y : R1(a,y)}| <= 1, |{z : R2(y,z)}| <= 1
```

일반 join을 더 쉬운 subclass로 제한했을 뿐, raw occurrence에서 predicate·entity·query program이 태어나는
불변량은 추가하지 않는다. Cycle82 RAPI도 occurrence proof ledger 위 exact join과 legal read를 이미 정의했고,
Cycle217~218은 `source anchor + value + query anchor + match law`가 모두 필요하다고 확정했다.

따라서 keyed join 구현이나 튜닝은 이름만 다른 반복이다.

## 3. inclusion은 semantic foreign key가 아니다

관측 relation instance에서 `R[A] ⊆ S[B]`인 inclusion dependency(IND)를 찾는 것만으로 두 column이 실제
foreign/primary-key 역할이라는 뜻은 아니다. VLDB의 multi-column FK 연구도 inclusion만 검사하면 무관한
column 사이에 많은 false positive가 생긴다고 보고하고, 후보를 likelihood score로 순위화한다.

시간 버전을 함께 본 temporal IND는 static snapshot보다 genuine IND를 더 잘 고르는 empirical evidence를 준다.
하지만 시작점은 여전히 table/attribute identity이고, dirty-data relaxation과 index를 둔 discovery다.
raw text의 entity·predicate·argument role을 만들지 않는다.

유한 prefix에서 future path law도 인증할 수 없다.

- FD 파괴: 같은 source key에 다른 target key를 가진 row를 미래에 하나 추가한다.
- IND 파괴: parent key set에 없는 child foreign-key value를 미래에 하나 추가한다.
- key 파괴: 두 segment에 같은 parent key와 다른 parent value를 각각 추가한다.

따라서 현재의 `functional + inclusion`은 미래 모든 extension의 schema law가 아니다. exact path가 되려면
constraint를 외부에서 공급·강제하거나, 위반 row를 exception/conflict ledger에 보존해야 한다.

## 4. 방향성 식별 반례

raw observation이 pair multiset `R={(a_i,b_i)}`만 준다고 하자. role name이나 type label이 없으면 같은 데이터는
`parent(a,b)`와 `inverse-child(b,a)` 두 schema로 모두 설명된다. relation이 one-to-one이면 양 방향 모두
functional이라 cardinality로도 방향을 고를 수 없다.

문자 출현 순서는 semantic FK 방향이 아니다. 능동/피동, 관계절, 대용표현은 같은 관계의 argument order를
바꿀 수 있다. 올바른 query path를 고르려면 다음 중 하나가 추가로 필요하다.

1. supplied type/column/relation label
2. parser와 entity linker
3. query 안에서 해석된 path program
4. 분포로 학습한 latent semantic role

1~3은 external schema/grounding이고, 4는 vector predictive quotient 또는 RAPI/program induction 병목이다.
GLIM C/J/T proper-part는 철자·형태 정보를 주지만 semantic edge direction certificate를 주지 않는다.

## 5. KJM 여섯 메커니즘 감사

### State

typed relations, primary/foreign-key schema `Σ`, relation-label path automaton `P`, PK/FK index,
unresolved reference와 collision/exception ledger, GLIM-C legal state. schema는 작아도 relation/index는 corpus와
함께 자란다.

### Write(address, value)

raw span을 entity row와 typed argument column으로 parse하고 key를 만든 뒤 FK constraint를 적용한다.
이미 구조화된 DB에는 exact지만 raw GLIM에는 row boundary, entity identity, role column, relation label이 없다.

### Compose(S_A, S_B)

global schema와 key identity가 참이면 relation union 뒤 index를 합칠 수 있다. 그러나 다음 두 경우가 있다.

```text
A: child c -> parent-key p, parent row는 아직 없음
B: parent-key p -> value x
```

A를 단독 closed state로 만들면 FK 위반이고, deferred state로 두면 unresolved-reference list가 필요하다.
또 A와 B가 각각 `p`를 unique parent로 가지면서 서로 다른 value를 담으면 두 state는 단독 valid여도 union은
key collision이다. merge/choose/keep-both 어느 것도 외부 identity law 없이 exact하지 않다.

### Read(query, state)

grounded anchor key와 parsed relation-label sequence가 있으면 `m`회의 indexed lookup으로 exact target을 읽는다.
둘 중 하나가 없으면 list/scan 또는 별도 semantic router가 필요하다.

### Credit

next-choice loss는 선택한 path가 현재 target 예측에 유용했는지는 평가한다. 그러나 observationally equivalent한
role 방향 가운데 실제 schema를 증명하거나 finite empirical IND를 future constraint로 만들지는 못한다.

### LegalOutput

retrieved value를 GLIM-C legal choice chain에서 normalize할 수 있다. 조건부 통과다.

### 메커니즘 판정

`State/Compose/Read`는 supplied DB schema 안에서 닫힌다. raw GLIM general predictor에서는 `Write`, query grounding,
`Credit`이 닫히지 않는다. 새로운 GLIM-owned state invariant가 없다.

## 6. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  주소와 value를 index에서 분리하고 current query로 필요한 row만 읽는다.

검증된 성공원리 B:
  exact compiler/join은 결과를 바꾸지 않는 constraint가 있을 때 효율화할 수 있다.

근본 구조:
  GLIM-C의 가역 문자·choice·boundary·legal execution은 value 운반과 출력 합법성에 쓰인다.
  semantic edge label과 FK 방향에는 쓰이지 않는다.

형식 계약:
  각 f_i가 partial function이고 FK가 만족되며 anchor/path grounding이 동일해야 F_p가 exact다.
  segment Compose는 unresolved reference와 key collision을 숨기면 안 된다.

공학 경로:
  query는 O(path length) indexed random lookup이 가능하다.
  relation rows, index, exception, path parser의 총 bytes와 irregular latency를 모두 센다.

generic 부분:
  PK/FK, FD/IND, relational join, graph path query, hash/B-tree index.

GLIM 고유분:
  supplied graph 이후에는 없음. TRUE가 raw role/path grounding을 controls보다 싸게 해야 귀속 가능하다.

미확인:
  C/J/T proper-part가 high-mass natural semantic edge 방향을 TOKEN/SHUFFLE보다 식별하는가.
```

## 7. matched TRUE/SHUFFLE/TOKEN

세 arm에 같은 extracted relation rows, PK/FK schema, path program, index/exception budget을 주면 navigation은
동일하게 성공한다. decoded string 뒤의 semantic tuple을 쓰므로 이는 DB executor의 양성이지 GLIM ownership이 아니다.

TRUE의 독립 주장은 raw GLIM proper-part만으로 entity/role/path grounding을 만들고,
`TRUE−max(SHUFFLE,TOKEN) ≥ 0.03 BPC`, nonlocal mass `≥5%`, 더 낮은 total bits/search를 동시에 보일 때만 가능하다.
현재 권위 증거는 이 gate 아래다.

## 8. 최종 판정

`NO_NEW_HYPOTHESIS__BLOCKED_REPEAT__A_FUNCTIONAL_FOREIGN_KEY_PATH_IS_A_FANOUT_ONE_SPECIAL_CASE_OF_THE_EXACT_SYMBOLIC_JOIN_ALREADY_SEALED_IN_CYCLE79_AND_RAPI__DETERMINISTIC_NAVIGATION_REQUIRES_TYPED_RELATIONS_ENFORCED_KEYS_A_GROUNDED_ANCHOR_AND_A_QUERY_PATH__FINITE_IND_AND_FD_OBSERVATIONS_DO_NOT_CERTIFY_FUTURE_DIRECTION_OR_REFERENTIAL_INTEGRITY__NO_GLIM_OWNED_WRITE_OR_CREDIT__NO_READY_CANDIDATE`

```text
맞음:
  참인 PK/FK/FD와 grounded path가 있으면 vector 없이 exact multi-hop read가 된다.

틀림:
  empirical inclusion이나 functional pattern만으로 semantic FK 방향이 태어난다.
  KJM이 Cycle79/RAPI와 비동형인 새 GLIM predictive state다.

미확인:
  raw GLIM proper-part가 자연 semantic role/path를 matched controls보다 유의미하게 ground하는가.

실행:
  코드·학습·CPU·GPU 0회. keyed join 계열은 반복차단.
```

## 9. 다음 비동형 frontier — existential witness generation

join은 저장된 target을 선택할 뿐, 말뭉치에 직접 저장되지 않은 entity/fact를 만들지 않는다. 다음에는
tuple-generating dependency(TGD)와 equality-generating dependency(EGD)의 chase처럼,

`ground facts + rule -> 새 relational fact 또는 existential witness`

를 생성하는 vectorless open-world state를 감사한다. 핵심은 weak/guarded acyclicity 아래 finite canonical chase와
Compose가 가능한지, Skolem witness가 raw GLIM 양쪽에서 안정된 주소가 되는지, 아니면 supplied ontology·rule과
growing proof ledger로 환원되는지다. 이는 `existing row lookup`이 아니라 `missing witness generation`이므로
Cycle267 join과 연산적으로 비동형인 다음 조건이다.

## 10. 1차 출처와 내부 경계

### 1차 출처

- Zhang et al., *On Multi-Column Foreign Key Discovery*: https://www.vldb.org/pvldb/vol3/R72.pdf
- Bornemann et al., *Efficient Discovery of Temporal Inclusion Dependencies in Wikipedia Tables*: https://openproceedings.org/2024/conf/edbt/paper-103.pdf
- Abo Khamis, Ngo, Suciu, *Computing Join Queries with Functional Dependencies*: https://arxiv.org/abs/1604.00111
- Pacaci, Bonifati, Özsu, *Regular Path Query Evaluation on Streaming Graphs*: https://arxiv.org/abs/2004.02012
- Yang et al., *Learning to Organize Knowledge and Answer Questions with N-Gram Machines*: https://arxiv.org/abs/1711.06744

### 내부 경계

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE79_NGRAM_MACHINE_SYMBOLIC_LEDGER_BOUNDARY_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE82_REVERSIBLE_PREDICATE_INVENTION_SYNTHESIS_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE217_TWO_SIDED_ANCHOR_ROUTE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE218_CORRELATIVE_PAIR_VALUE_CARRIER_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE251_PREFIX_IDENTIFIABLE_ROUTE_CREDIT_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE266_FUTURE_CLOSED_RELATIONAL_KEY_BOUND_2026-08-30.md`

