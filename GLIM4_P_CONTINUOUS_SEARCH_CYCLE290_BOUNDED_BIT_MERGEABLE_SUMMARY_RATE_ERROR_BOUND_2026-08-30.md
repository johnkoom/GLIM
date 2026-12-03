# GLIM4-P 연속탐색 Cycle 290 — bounded-bit mergeable summary의 기억·오류 경계

작성일: 2026-08-30  
상태: `NEW_FINITE_PRECISION_RATE_ERROR_QUANTIFICATION__AGGREGATE_SKETCH_AND_ORDERED_FINGERPRINT_POSITIVE__SEMANTIC_POINT_READ_OMEGA_K__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. GOAL 관문

```text
활성 GOAL:
  GLIM 문자-비트와 합법 실행·조립을 인과적으로 보존하면서 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 general predictor를 찾는다.

현재 병목:
  exact point Read는 relation 정보량만큼 장부가 필요하다. approximation이 이를 질적으로 바꾸는지 미확정이다.

이번 직접 메커니즘:
  total B-bit summary가 K개의 동적 relation value를 허용오류 D로 선택 읽을 때의 하한과,
  실제 mergeable sketch가 지원하는 query class를 분리한다.

범위:
  generic sketch 구현·튜닝은 반복하지 않고 수학적 존재조건만 감사한다.
```

## 1. mergeable summary의 실제 양성

Count-Min sketch는 known key별 frequency vector의 linear summary다. update를 hashed counters에 더하고, 두 stream의
counter arrays를 더하면 합친 stream의 summary가 된다. point-frequency query는 `O(1/epsilon log(1/delta))` counters로
additive error와 failure probability를 제어할 수 있다.

이것은 실제 양성이다.

```text
가능:
  supplied item key의 frequency, range sum, inner product, heavy-hitter aggregate
  commutative stream union과 분산 merge

불가능:
  item key의 semantic birth
  occurrence order와 source-query binding
  arbitrary past occurrence의 독립 value 복원
```

ordered stream에는 polynomial/Rabin fingerprint 같은 또 다른 조건부 양성이 있다.

```text
H(A ++ B) = H(A) * r^|B| + H(B) mod p
```

길이와 fingerprint를 함께 두면 order-sensitive associative segment Compose와 whole-string equality 검사가 가능하다.
그러나 한 fingerprint에서 임의 과거 위치의 bit나 동적 relation value를 꺼낼 수는 없다. point index를 추가하면 장부가
돌아온다.

## 2. 새 정량 경계 — 근사 point Read도 선형정보를 요구한다

K개의 독립 균등 relation bit를 `X=(X_1,...,X_K)`, B-bit memory를 M이라 하자. later query가 균등한 index I를 주고
decoder가 `X_I`를 평균 오류 D로 답한다고 하자. public randomness가 있어도 독립 randomness를 state와 함께 조건화하면
다음이 성립한다.

```text
H(X) = K
H(X | M) <= sum_i H(X_i | M) <= K * h2(D)
I(X;M) >= K * [1 - h2(D)]
B >= K * [1 - h2(D)]
```

`h2`는 binary entropy다.

```text
D = 0.01  -> B >= 약 0.919 K bits
D = 0.10  -> B >= 약 0.531 K bits
D -> 0.50 -> lower bound가 0으로 감
```

즉 답을 거의 맞게 선택 읽으려면 독립 fact 수에 선형인 기억이 남는다. sublinear memory가 가능하려면 최소 하나가
성립해야 한다.

1. query 가능한 relation 수 자체가 sublinear다.
2. values가 shared law 아래 독립이 아니어서 conditional entropy가 작다.
3. query mass의 큰 tail을 버리고 높은 오류를 허용한다.
4. query가 value에 관한 추가 side information을 다시 제공한다.
5. 원문·외부 store를 재탐색한다.

1·3은 cache/rate-distortion, 5는 rescan/external ledger다. 2와 4만 GLIM 고유 shared law의 열린 문이 될 수 있다.

## 3. next prediction과 arbitrary point query는 다르다

language model의 expected log loss는 모든 과거 fact의 균등 point query를 요구하지 않는다. 미래에 거의 묻히지 않는
relation은 버려도 평균 BPC 영향이 작을 수 있다. 따라서 위 하한이 곧 모든 approximate LM의 불가능성은 아니다.

하지만 이 완화는 query distribution과 허용왜곡을 명시해야 한다.

```text
필수 측정:
  relation-dependent future probability mass
  memory miss가 만든 conditional NLL/BPC regret
  same query distribution에서 total summary bits
  source/query route bits와 decoder 비용
```

낮은 질량만 남긴 성공을 `일반 동적 의미기억`으로 부르거나, frequency error를 semantic Read error로 바꾸면 틀리다.

## 4. order·Compose·Read 삼분

```text
commutative linear sketch:
  Compose 좋음, aggregate query 좋음, order와 occurrence identity 소실.

noncommutative polynomial fingerprint:
  order-sensitive Compose 좋음, whole-sequence equality 좋음, local point Read 불가.

indexed summary:
  selective Read 가능, key/index/value 또는 shared reconstruction law가 필요.
```

따라서 `mergeable + ordered + arbitrary selective Read + sublinear bits`는 independent open-world facts에서 동시에 성립하지
않는다. summary가 지원하는 query class를 축소하거나 source law를 추가해야 한다.

## 5. GLIM과의 실제 교집합

raw canonical GLIM bits를 counter hash나 polynomial operand로 직접 쓰면 vector embedding 전처리는 피할 수 있고,
GLIM-C는 legal output을 보장한다. 그러나 같은 연산은 length/frequency-matched SHUFFLE과 TOKEN binary code에도 적용된다.

```text
GLIM 고유로 남으려면:
  같은 relation query distribution과 error D에서
  B_TRUE < min(B_SHUFFLE, B_TOKEN)

또는 같은 total B에서
  D_TRUE < min(D_SHUFFLE, D_TOKEN)

그리고 nonlocal affected mass >= 5%, conditional gain >= 0.03 BPC.
```

canonical proper-part가 value residual이나 source-query pairing을 controls보다 더 예측한다는 natural evidence가 없으므로
현재는 ownership을 줄 수 없다.

## 6. State/Write/Compose/Read/Credit/LegalOutput

```text
State:
  GLIM-C legal state + B-bit counters/fingerprint + hash seeds + length/boundary
  + query constructor와 허용 error contract.

Write(address,value):
  supplied exact key에는 hashed counter update 가능.
  raw occurrence에서 semantic address를 낳는 법은 없음.

Compose(S_A,S_B):
  frequencies는 counter addition.
  ordered whole-string identity는 polynomial concatenation.

Read(query,state):
  known-key approximate frequency 또는 whole-sequence equality만 가능.
  arbitrary dynamic relation point Read는 rate-error 하한 또는 index를 요구.

Credit:
  sketch error/memory penalty를 next NLL과 함께 최적화할 수 있음.
  relation binder와 query pairing의 credit은 없음.

LegalOutput:
  GLIM-C legal branch normalization은 가능.
```

## 7. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  같은 known-key evidence는 linear count로 합치면 occurrence log를 줄일 수 있다.

검증된 성공원리 B:
  relation value가 shared law로 예측될 때 residual만 저장할 수 있다.

사용하는 GLIM 근본 구조:
  canonical choice event와 legal output. semantic key는 제공하지 않음.

형식 계약:
  query class, error D, failure delta, total bit precision, Compose law를 모두 명시해야 함.

공학 경로:
  counter width, hash seeds, query index, collision recovery, decoder probe와 memory traffic을 포함한다.

generic 부분:
  Count-Min/linear sketch, fingerprint, randomized INDEX, rate-distortion.

GLIM 고유분:
  matched controls보다 작은 query-conditioned residual rate가 있을 때만 인정.

미확인:
  later raw GLIM query가 source value의 decoder-side information을 controls보다 더 많이 제공한다.
```

## 8. 과거 실패 환원

```text
finite-field sparse recovery        -> Cycle4 bounded algebraic ledger
predictive rate-distortion state    -> Cycle16·174 right-congruence/cache
hashed context frequency            -> Cycle65·102 LCC/Count-Min
randomized point retrieval          -> Cycle281 one-way INDEX
adaptive/list lookup                -> Cycle225·226 route/index ledger
shared law + residual               -> Cycle166·215·250 learner-ledger split
```

Cycle290의 새 진전은 sketch 후보가 아니라 허용오류 D에 따른 explicit memory lower bound와, aggregate/equality/semantic
point query를 한 이름 아래 섞지 못하게 query class를 고정한 것이다.

## 9. 판정

```text
맞음:
  Count-Min류 linear sketch는 known-key aggregate를 작은 mergeable state로 근사한다.
  polynomial fingerprint는 작은 state로 ordered segment equality를 합성한다.
  independent relation point Read는 constant error에서도 fact 수에 선형인 정보가 필요하다.

틀림:
  mergeable frequency sketch가 dynamic semantic address와 occurrence value를 학습한다.
  ordered fingerprint가 내부 relation을 선택 복원한다.
  fixed B-bit approximate state가 높은 recall로 unbounded independent relations를 읽는다.

미확인:
  raw future GLIM query가 source relation value와 controls보다 강한 decoder-side correlation을 제공한다.
```

최종 판정은

`NEW_BOUNDED_BIT_MERGEABLE_SUMMARY_BOUND__COUNT_MIN_AND_OTHER_LINEAR_SKETCHES_ARE_REAL_SUBLINEAR_MERGEABLE_POSITIVES_FOR_KNOWN_KEY_AGGREGATE_FREQUENCY_QUERIES_WITH_EXPLICIT_EPSILON_DELTA_ERROR__POLYNOMIAL_FINGERPRINTS_ARE_REAL_ORDER_SENSITIVE_ASSOCIATIVE_COMPOSE_POSITIVES_FOR_WHOLE_SEQUENCE_EQUALITY__NEITHER_CREATES_SEMANTIC_KEYS_OR_SUPPORTS_ARBITRARY_INTERNAL_RELATION_READ__FOR_K_INDEPENDENT_UNIFORM_RELATION_BITS_ENCODED_IN_A_B_BIT_STATE_AND_A_UNIFORM_LATER_INDEX_QUERY_WITH_AVERAGE_ERROR_D_INFORMATION_INEQUALITY_GIVES_B_AT_LEAST_K_TIMES_ONE_MINUS_BINARY_ENTROPY_OF_D_EVEN_WITH_INDEPENDENT_PUBLIC_RANDOMNESS__HIGH_RECALL_APPROXIMATE_POINT_READ_THEREFORE_REMAINS_LINEAR_IN_QUERY_RELEVANT_INFORMATION__SUBLINEAR_MEMORY_REQUIRES_LOW_QUERY_MASS_SHARED_VALUE_LAW_DECODER_SIDE_INFORMATION_OR_EXTERNAL_RESCAN__RAW_GLIM_BITS_CAN_DRIVE_THE_SKETCH_AND_LEGAL_EXECUTOR_DIRECTLY_BUT_MATCHED_TOKEN_AND_SHUFFLE_CODES_CAN_DO_THE_SAME__NO_CONTROL_BEATING_GLIM_SPECIFIC_QUERY_CONDITIONAL_RATE_OR_ADDRESS_BINDING_LAW__NO_READY_CANDIDATE`

이다. 코드·학습·CPU/GPU는 실행하지 않는다.

## 10. 다음 비동형 관문

위 하한은 query가 index만 주고 value에 관한 추가 단서를 주지 않는 경우다. 다음에는 future query 자체가 answer와 상관된
side information을 재방출할 때 Slepian-Wolf/Wyner-Ziv형 conditional memory reduction이 가능한지 감사한다.

```text
핵심 질문:
  encoder가 future query를 미리 모르더라도 raw source relation X를 압축해 두고,
  later raw GLIM query Y를 decoder side information으로 써 X를 복원할 수 있는가?

즉시 관문:
  paired (X_i,Y_i) index를 외부에서 주면 route oracle.
  exact literal 반복이면 LCC/self-cue.
  semantic paraphrase similarity면 learned vector/binder.
  conditional entropy만 줄고 source-query pairing bits가 남으면 learner+ledger.

통과조건:
  pairing·route를 포함한 total conditional rate가 controls보다 작고,
  raw GLIM proper-part가 source와 query 양쪽에서 같은 decoder law를 직접 실행한다.
```

## 1차 출처

- Cormode & Muthukrishnan, *An Improved Data Stream Summary: The Count-Min Sketch and its Applications*:
  https://dimacs.rutgers.edu/~graham/pubs/papers/cm-full.pdf
- Agarwal et al., *Mergeable Summaries*:
  https://doi.org/10.1145/2500128
- Kremer, Nisan, Ron, *On Randomized One-Round Communication Complexity*:
  https://doi.org/10.1007/s000370050018
- Shannon, *Coding Theorems for a Discrete Source With a Fidelity Criterion*:
  https://gwern.net/doc/cs/algorithm/information/1959-shannon.pdf

## 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE4_FINITE_FIELD_SKETCH_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE16_PREDICTIVE_RATE_DISTORTION_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE174_EXACT_ONLINE_ERASURE_EQUIVALENCE_AND_APPROXIMATE_RETENTION_CLOSURE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE225_LIST_DECODED_GATHER_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE226_RECOMPUTE_OR_STORE_ROUTE_TRILEMMA_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE250_QUERY_SET_CONDITIONAL_LEDGER_CODE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE281_SESSION_WIDTH_LAST_OCCURRENCE_INDEX_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE289_FIXED_DIMENSION_ADDITIVE_SUFFICIENT_STATISTIC_BOUND_2026-08-30.md`
