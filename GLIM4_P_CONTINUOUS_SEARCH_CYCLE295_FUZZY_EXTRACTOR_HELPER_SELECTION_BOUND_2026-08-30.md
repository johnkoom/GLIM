# GLIM4-P 연속탐색 Cycle 295 — fuzzy extractor·helper selection 경계

작성일: 2026-08-30  
상태: `NEW_HELPER_SELECTION_TRILEMMA__FUZZY_REPRODUCTION_POSITIVE__GLOBAL_HELPER_FREE_KEY_COLLAPSES_ON_CONNECTED_METRIC__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. GOAL 관문

Cycle294의 document exchange는 correct paired near-copy를 decoder에 공급했다. 이번에는 fuzzy extractor·secure sketch가
source와 later query의 noisy surface에서 vector 없이 동일 discrete key를 만들어 이 pairing oracle을 제거하는지 감사한다.

```text
활성 GOAL 병목:
  source Write와 later query Read가 같은 relation address를 독립적으로 재생성해야 함.

후보 직접 메커니즘:
  Gen(w)->(R,P), Rep(w',P)->R를 raw GLIM source/query에 적용하고 R을 relation key로 사용.

직접 측정:
  metric distance t, helper P bits와 선택비용, collision/exception,
  retained occurrence rows, Compose state growth, TRUE/SHUFFLE/TOKEN total BPC.
```

## 1. 문헌의 실제 양성

Dodis·Ostrovsky·Reyzin·Smith의 secure sketch는 metric space `(M,dis)`에서 다음을 보장한다.

```text
s = SS(w)
if dis(w,w') <= t:
  Rec(w',s) = w
```

fuzzy extractor는 원본 w에서 random key R과 public helper P를 만든다.

```text
(R,P) <- Gen(w)
if dis(w,w') <= t:
  Rep(w',P) = R
```

secure sketch와 extractor seed x를 결합하는 표준 구성에서는 `P=(SS(w),x)`다. Hamming distance, set difference,
edit distance에서 실제 구성이 있다. 즉 noisy measurement와 **그 measurement에서 생성된 matching helper**가 있으면 원본이나
stable random key를 복원하는 것은 실제 양성이다.

## 2. 가장 중요한 오해 차단

fuzzy extractor 정의는 두 noisy 관측이 각각 `Gen`을 독립 실행하면 같은 R이 나온다고 말하지 않는다. 보장은 오직
원본 Gen이 낸 P를 later Rep에 공급할 때다.

```text
보장됨:
  (R_i,P_i)=Gen(w_i)
  Rep(w'_i,P_i)=R_i, if dis(w_i,w'_i)<=t

보장 안 됨:
  Gen(w_i).R = Gen(w'_i).R
  Rep(w'_i,P_j)=R_i for unknown j
```

인증에서는 사용자 identity가 어느 enrollment record의 P를 쓸지 이미 정한다. GLIM semantic memory에서는 바로 그
`i` 또는 `P_i` 선택이 아직 없는 relation address다.

## 3. helper 선택 삼분경계

M개 source occurrence에 대해 `(R_i,P_i,value_i)`를 썼다고 하자. query w'에서 correct P를 고르는 방법은 세 가지뿐이다.

```text
1. query가 i 또는 P_i를 명시:
   supplied pointer/certificate.

2. 모든 P_i를 Rep에 넣어 봄:
   O(M) scan/recompute; 어떤 R이 정답인지 검증할 추가 witness도 필요.

3. query feature로 P_i 후보를 index:
   literal anchor면 content-address cache,
   learned similarity면 binder/vector/hash index,
   per-key posting이면 relation ledger.
```

P는 공개 가능하지만 무료 상태는 아니다. source마다 다른 helper와 key/value association을 보존하면 State는 enrollment 수와
함께 자란다. 여러 occurrence가 P를 공유해도 서로 다른 R/value를 고르는 instance selector는 남는다. type-level로 합치면
occurrence selective Read를 잃는다.

## 4. global helper-free key의 연결성 반례

helper 선택을 없애려고 하나의 deterministic map `K:M->A`가 모든 t-close pair에 같은 key를 준다고 하자.

```text
dis(w,w') <= t  =>  K(w)=K(w')
```

metric threshold graph `G_t`의 edge를 t-close pair로 두면 equality의 transitivity 때문에 K는 각 connected component에서
상수다. Hamming cube는 `t>=1`이면 one-bit flip으로 connected이고, 일반 edit-string 공간도 one-symbol insertion/deletion
경로로 connected다. legal surface sequence도 single-character edit 경로를 허용하면 같은 문제가 생긴다.

따라서 nontrivial helper-free robust key에는 다음 중 하나가 필요하다.

```text
disconnected support 또는 넓은 margin -> Cycle222 Gács-Körner/common component
일부 edge에서 disagreement 허용       -> Cycle223 noisy common key
source-dependent helper P              -> helper/enrollment ledger
learned/nonmetric partition             -> binder/partition learner
```

fuzzy extractor가 nontrivial R을 만드는 이유는 바로 P가 w에 따라 달라져 overlapping metric balls를 구별하기 때문이다.
P를 global constant로 만들고 모든 close pair를 보장하면 rich address도 같이 붕괴한다.

## 5. GLIM에 옮겼을 때

raw GLIM code를 w로 두고 Hamming/edit distance를 쓰면 vector 없이 ECC/syndrome 연산을 할 수 있다. GLIM-C legal boundary와
proper-part는 orthographic noise의 metric feature가 될 수 있다. 하지만 이는 다음을 주지 않는다.

```text
semantic paraphrase가 raw GLIM metric radius t 안에 든다는 보장
같은 surface가 context마다 다른 relation을 갖는 경우의 분리
later query가 어느 helper P_i를 써야 하는지의 선택
next-choice loss에서 metric/threshold를 학습하는 credit law
```

metric을 natural semantics에 맞게 학습하면 symbolic rules, learned hash, support graph 또는 vector binder가 된다. 고정 GLIM
edit metric은 Cycle294의 edit-wave/anchor 실패 계열이며 matched controls보다 canonical ownership이 없었다.

fuzzy extractor의 uniform random R은 value를 안전하게 keying하는 generic 후처리다. R 자체에 semantic composition law가
없으므로 GLIM relation type 또는 predictive future를 새로 만들지 않는다.

## 6. Compose 경계

segment A와 B에서 각각 만든 enrollment set을 상태라 하면 가장 직접적인 합성은 record union이다.

```text
S(A) = {(P_i,R_i,value_i)}
S(B) = {(P_j,R_j,value_j)}
Compose(S(A),S(B)) = S(A) union S(B)
```

이는 associative하지만 state가 occurrence와 함께 자라는 분산 장부다. helper를 중복제거하거나 type별로 합치면 같은 P/type
안의 서로 다른 value와 recency/provenance를 잃는다. query가 cross-boundary source를 읽으려면 union 안의 correct helper를
찾는 index가 계속 필요하다.

고정크기 global sketch로 모든 P/value를 합치면 Cycle290의 random-access information bound가 적용된다. approximate selective
Read도 query-relevant independent bits 수에 비례한 memory를 피하지 못한다.

## 7. State/Write/Compose/Read/Credit/LegalOutput

```text
State:
  GLIM-C + metric/ECC law + enrollment helpers P_i + R_i-to-value postings + exceptions.

Write(address,value):
  Gen(w_i)로 R_i,P_i를 만들 수 있으나 relation address는 P_i record identity에 외부화됨.

Compose(S_A,S_B):
  helper/posting union은 associative하지만 occurrence-linear ledger.
  fixed summary는 arbitrary point Read 정보를 잃음.

Read(query,state):
  correct P_i가 주어지면 Rep(w',P_i)=R_i로 direct Read 가능.
  P_i가 없으면 scan/index/pointer가 필요.

Credit:
  fixed metric error correction에는 correctness proof가 있음.
  natural next-loss가 helper 선택과 semantic metric을 학습하는 route는 없음.

LegalOutput:
  retrieved value vote를 GLIM-C legal branch distribution으로 exact normalize 가능.
```

## 8. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  주소와 value를 섞지 않고 discrete key R과 helper/value record로 분리하면 noisy Read가 가능하다.

검증된 성공원리 B:
  bounded noise 아래 ECC residual을 저장하면 full source보다 작은 conditional memory가 가능하다.

사용하는 GLIM 근본 구조:
  character-to-bit direct stream, legal boundary, proper-part orthographic sharing.

형식 계약:
  Rep correctness는 matching P와 dis<=t에 조건부다.
  helper-free universal agreement은 threshold graph component 안에서 상수다.

공학 경로:
  bitwise syndrome/ECC는 packed integer로 구현 가능하지만 P selection, posting, scan 총비용을 센다.

generic 부분:
  secure sketch, error-correcting code, randomness extractor, enrollment record.

GLIM 고유분:
  semantic positive pair의 helper+exception+route bits를 TRUE만 controls보다 줄이는 부분.

미확인:
  natural nonlocal semantics가 GLIM fixed metric의 separated low-radius components를 이룬다는 주장.
```

## 9. 과거 실패 환원과 matched gate

```text
matching helper supplied        -> paired side information / certificate
per-occurrence helper records   -> exact relation ledger
all-helper trial                -> recompute/scan route
literal metric index            -> self-cue/content cache
global exact robust key         -> Gács-Körner connected-component collapse
approximate global key          -> noisy common key/Boolean hash
learned semantic distance       -> binder/vector/support graph
fixed GLIM edit distance        -> edit-wave and anchor ownership failures
```

TRUE/SHUFFLE/TOKEN에는 같은 metric radius, ECC family, helper bits, random seeds, posting capacity, scan budget을 줘야 한다.
TRUE만 natural nonlocal relation mass `>=5%`에서 helper selection 없이 same-key rate를 높이고 total BPC를 `>=0.03` 줄인다는
고유 예측이 없다. 코드 관문을 열지 않는다.

## 10. 판정

```text
맞음:
  matching helper P와 t-close query가 주어지면 stable discrete key 또는 원본을 vector 없이 복원할 수 있다.
  이는 noisy value/address transport의 실제 양성이다.

틀림:
  fuzzy extractor가 두 noisy 관측의 독립 Gen만으로 같은 semantic key를 만든다.
  public helper는 저장·선택비용이 없는 global law다.
  global helper-free exact robust key가 connected metric space에서 많은 relation address를 만든다.

미확인:
  raw GLIM semantic source/query가 controls와 분리되는 disconnected low-radius metric support를 가진다.
```

최종 판정은

`NEW_FUZZY_EXTRACTOR_HELPER_SELECTION_BOUND__SECURE_SKETCHES_RECONSTRUCT_W_AND_FUZZY_EXTRACTORS_REPRODUCE_R_FROM_W_PRIME_ONLY_WHEN_THE_MATCHING_HELPER_S_OR_P_GENERATED_FROM_W_IS_SUPPLIED_AND_DISTANCE_IS_AT_MOST_T__INDEPENDENT_GEN_CALLS_ON_NEARBY_INPUTS_ARE_NOT_GUARANTEED_TO_OUTPUT_THE_SAME_R__FOR_M_STORED_RELATIONS_SELECTING_THE_CORRECT_HELPER_IS_THE_MISSING_SEMANTIC_ADDRESS__PER_RECORD_HELPER_SEED_KEY_VALUE_ASSOCIATIONS_GROW_AN_ENROLLMENT_LEDGER_WHILE_TRYING_ALL_HELPERS_IS_SCAN_AND_INDEXING_HELPERS_REQUIRES_ANOTHER_ROUTE__ANY_HELPER_FREE_DETERMINISTIC_KEY_THAT_AGREES_ON_EVERY_T_CLOSE_PAIR_IS_CONSTANT_ON_EACH_CONNECTED_COMPONENT_OF_THE_THRESHOLD_GRAPH__HAMMING_AND_EDIT_SPACES_ARE_CONNECTED_UNDER_ELEMENTARY_EDITS_SO_NONTRIVIAL_KEYS_REQUIRE_DISCONNECTED_SUPPORT_MARGIN_SOURCE_DEPENDENT_HELPERS_OR_APPROXIMATE_DISAGREEMENT__GLIM_C_SUPPLIES_ORTHOGRAPHIC_LEGALITY_NOT_A_HIGH_MASS_SEMANTIC_METRIC_OR_HELPER_SELECTOR__PRIOR_CANONICAL_EDIT_ALIGNMENT_FAILED_MATCHED_OWNERSHIP__NO_READY_CANDIDATE`

이다. 코드·학습·CPU/GPU를 실행하지 않는다.

## 11. 다음 비동형 관문

exact helper-free robust key는 연결성 때문에 붕괴한다. 다음에는 **locality-sensitive hashing·fuzzy hashing**이 일부 edge의
disagreement와 collision을 허용하면서 source/query가 helper 없이 같은 bit bucket을 독립 계산하는지 감사한다.

```text
질문:
  raw GLIM proper-part hash family가 semantic positive pair에는 높은 collision,
  unrelated negative pair에는 낮은 collision을 내며 multi-table posting 총비용까지 줄이는가?

통과조건:
  vector/learned embedding 없이 raw GLIM legal operations만 사용.
  occurrence helper나 supplied pair label 없이 online bucket Write/Read.
  false positive candidate list와 hash-table rows를 포함해 sublinear state/Read.
  TRUE가 matched TOKEN/SHUFFLE보다 natural nonlocal collision gap과 BPC를 개선.

즉시 폐쇄:
  literal edit/Hamming similarity만 사용 -> self-cue/edit failure.
  semantic positive pairs로 hash 학습      -> two-view binder/supervision.
  많은 tables/postings로 recall 확보       -> approximate relation ledger.
```

## 1차 출처

- Yevgeniy Dodis, Rafail Ostrovsky, Leonid Reyzin, Adam Smith,
  *Fuzzy Extractors: How to Generate Strong Keys from Biometrics and Other Noisy Data*:
  https://arxiv.org/abs/cs/0602007

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE217_TWO_SIDED_ANCHOR_ROUTE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE222_GACS_KORNER_COMMON_ROUTE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE223_NOISY_COMMON_KEY_DISTILLATION_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE225_LIST_DECODED_GATHER_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE226_RECOMPUTE_OR_STORE_ROUTE_TRILEMMA_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE250_QUERY_SET_CONDITIONAL_LEDGER_CODE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE263_SYNC_TREE_CODE_NO_FREE_ANCESTRY_CERTIFICATE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE290_BOUNDED_BIT_MERGEABLE_SUMMARY_RATE_ERROR_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE294_EDIT_DOCUMENT_EXCHANGE_PAIRED_NEAR_COPY_BOUND_2026-08-30.md`
- `GLIM4_01_CAUSAL_EDIT_WAVE_MEMORY_10M_SCOUT.json`
- `GLIM4_01_CANONICAL_GATED_ALIGNMENT_WAVE_10M_SCOUT.json`
