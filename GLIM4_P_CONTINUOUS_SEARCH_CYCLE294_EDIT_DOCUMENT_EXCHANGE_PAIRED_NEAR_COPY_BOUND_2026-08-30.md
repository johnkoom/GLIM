# GLIM4-P 연속탐색 Cycle 294 — edit document exchange·paired near-copy 경계

작성일: 2026-08-30  
상태: `NEW_DOCUMENT_EXCHANGE_CONDITIONAL_SKETCH_POSITIVE__PAIRED_NEAR_COPY_AND_LITERAL_ROUTE__SYNC_STRING_REPEAT_BLOCK__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. GOAL 관문과 중복 정정

Cycle293은 synchronization string과 document exchange를 다음 증거원으로 제안했다. 현재 파일 감사를 해보니
synchronization string/tree code는 Cycle263에서 이미 닫혔다. 별도 index alphabet과 certificate redundancy로 이미 아는
물리 위치를 운반하며 semantic address를 만들지 않는다는 판정이다. 이 부분은 재실험하지 않는다.

이번 Cycle의 새 감사 대상은 **external per-position sync symbol 없이도**, decoder가 가진 edit-close document를 이용해
source를 작은 sketch로 복원하는 one-way document exchange의 조건부 양성뿐이다.

```text
활성 GOAL 병목:
  later query가 어느 past source를 가리키는지 선택하고 필요한 value를 작은 nonvector state에서 복원.

새 증거의 직접 메커니즘:
  source F를 전부 저장하지 않고 sketch S(F)를 저장한 뒤,
  decoder의 paired near-copy F'와 S(F)로 F를 복원.

직접 측정:
  edit distance k, source length n, summary bits, paired-reference 공급 여부,
  candidate source 수 M, selector/posting/scan bits, matched TRUE/SHUFFLE/TOKEN total cost.
```

## 1. document exchange의 실제 양성

Haeupler의 one-way document exchange는 n-bit file F와 `ED(F,F')<=k`인 특정 related file F'가 decoder에 있을 때,
randomized `O(k log(n/k))`-bit summary로 F를 high probability로 복원한다. 이 크기는 order-optimal이다. deterministic
version은 `O(k log^2(n/k))` bits다.

이는 중요한 실제 양성이다.

```text
source payload n bits
+ paired near-copy F'
+ edit residual summary Theta(k log(n/k))
=> whole literal F reconstruction
```

`k=o(n)`이면 full source보다 훨씬 작은 conditional memory가 가능하다. 그러나 `k=delta*n`인 constant edit fraction에서는
summary가 `Theta(n*delta*log(1/delta))`로 n에 선형이다. semantic paraphrase처럼 literal edit distance가 작다는 보장이
없으면 sublinear conclusion도 없다.

## 2. theorem이 이미 공급하는 것

document exchange의 decoder는 어떤 F'가 F와 paired됐는지 알고 시작한다. 알고리즘이 해결하는 것은 그 pair 내부의
삽입·삭제·치환 alignment와 edit residual이지, corpus의 M개 past blocks 중 어느 것이 current query의 source인지가 아니다.

```text
given by theorem:
  one source F
  its paired side document F'
  ED(F,F') <= k

missing in GLIM semantic memory:
  current query가 가리키는 source block j in {1,...,M}
  F'_query가 literal near-copy라는 보장
  source block boundary와 semantic value field
```

후보 source가 C개 남으면 correct sketch/helper를 고르는 selector에 최소 `log2 C` bits의 구별정보가 필요하다. query가
literal content만으로 candidate를 유일하게 만들면 self-cue/content address다. 그렇지 않으면 per-block posting, scan,
learned matcher 또는 supplied pointer가 필요하다.

따라서 document exchange는 Cycle291의 paired decoder side information을 **unaligned edit channel까지 확장한 value
compression 양성**이다. relation address birth는 그대로 남는다.

## 3. GLIM prefix-free와 self-synchronization의 구분

GLIM executable language는 correct character boundary에서 prefix-free parsing과 exact normalization을 제공한다. 그러나
prefix-free는 insertion/deletion 뒤 임의 bit phase에서 원 boundary로 자동 복귀한다는 뜻이 아니다.

Cycle243의 실제 GLIM special-code 반례는 다음과 같다.

```text
special 1: 00001
special 2: 00010

...00001|00001|00001...
한 bit 이동
...00010|00010|00010...
```

두 phase가 모두 영원히 합법이므로 canonical GLIM codebook은 self-synchronizing/comma-free가 아니다. 따라서 GLIM-C의
prefix-free grammar가 document exchange의 alignment sketch를 공짜로 대체하지 않는다.

synchronization string을 덧붙이는 해법은 Cycle263과 같다. payload symbol마다 별도 index symbol을 붙이는 generic
certificate이며 TRUE/TOKEN/SHUFFLE에 같은 비용으로 적용된다.

## 4. canonical edit geometry의 과거 자연증거

canonical GLIM이 orthographically related character에 더 작은 edit residual을 주면 document exchange의 k를 줄일 가능성은
형식적으로 있다. 하지만 이 원리는 새 가설이 아니다.

```text
GLIM prefix-edit groupoid:
  중간 edit를 축약하면 endpoint relation,
  보존하면 lossless relation stream으로 환원. 구현 금지 판정.

Causal Edit-Wave Memory 10M:
  TRUE gain    0.086423 BPC
  SHUFFLE gain 0.085182 BPC
  TOKEN gain   0.105494 BPC
  TOKEN이 TRUE보다 0.019071 BPC 더 좋아 KILL.

Canonical-Gated Alignment Wave 10M:
  TRUE gain    0.053028 BPC
  SHUFFLE gain 0.058203 BPC
  TOKEN gain   0.058683 BPC
  두 control이 모두 TRUE보다 좋아 KILL.

Canonical Anchor Survival Map:
  CLOSE_WORD_SUFFIX_ANCHOR_AXIS.
```

즉 edit alignment 자체의 generic 예측 이득은 있었지만 canonical assignment 소유권은 실측에서 없었다. document exchange
hash hierarchy로 같은 literal-edit 축을 다시 구현하는 것은 실패 반복이다.

## 5. Compose 경계

문헌의 sketch `S(F)`는 whole paired document reconstruction 계약이다. 다음 등식은 정리에서 자동으로 주어지지 않는다.

```text
S(A ++ B) = Compose(S(A), S(B))
```

multilevel block hashes와 matching boundary는 concatenation offset과 cross-boundary edits에 의존할 수 있다. exact segment
Compose를 만들려면 length/offset, boundary blocks, hash hierarchy 또는 locally-consistent content boundary를 더 보존해야 한다.
그 마지막 경로는 이미 Cycle37/51의 compressed history index·content-synchronized landmark다.

설령 mergeable edit sketch를 얻어도 paired F'와 source selector의 부재는 해결되지 않는다. 즉 Compose engineering 개선은
address birth의 대체물이 아니다.

## 6. State/Write/Compose/Read/Credit/LegalOutput

```text
State:
  GLIM-C + source-block edit sketch + block metadata + paired-reference selector/posting residual.

Write(address,value):
  known source block F의 sketch는 쓸 수 있음.
  future query가 어떤 F'로 올지, 어느 source j와 pair인지 모르면 address는 미정.

Compose(S_A,S_B):
  theorem 자체는 arbitrary associative sketch Compose를 보장하지 않음.
  boundary/hash hierarchy를 추가하면 literal compressed-index state가 됨.

Read(query,state):
  correct F'와 correct S(F)가 주어지면 F를 복원.
  M개 source 중 sketch를 고르는 semantic Read는 별도 route가 필요.

Credit:
  edit reconstruction error는 hash/block choices에 도달.
  next-choice NLL은 source-query pair를 정하는 semantic credit를 제공하지 않음.

LegalOutput:
  복원/검색 결과를 GLIM-C legal branch distribution으로 normalize 가능.
```

## 7. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  decoder가 correlated near-copy를 가지면 source 전체 대신 conditional residual만 저장할 수 있다.

검증된 성공원리 B:
  content-derived multiscale hashes는 explicit per-symbol position tag 없이 insertion/deletion alignment를 복구할 수 있다.

사용하는 GLIM 근본 구조:
  literal character-bit stream, legal boundaries, proper-part shared edit structure.

형식 계약:
  paired F', ED<=k, reconstruction target F가 먼저 정의돼야 한다.
  prefix-free와 self-synchronizing을 혼동하지 않는다.

공학 경로:
  k=o(n) paired near-copy에서 summary O(k log(n/k)); selector/index와 decode work를 포함.

generic 부분:
  edit distance, block hashing, document exchange, error-correcting redundancy.

GLIM 고유분:
  canonical assignment가 same semantic relation의 edit k와 total summary bits를 controls보다 줄이는 부분.

미확인:
  natural semantic source-query가 high mass로 literal edit-close하고 canonical GLIM만 k를 크게 줄인다는 주장.
```

## 8. 과거 실패 환원

```text
synchronization string/tree code -> Cycle263 supplied certificate
content-derived stable boundary  -> Cycle37/51 compressed index/landmark
paired literal near-copy         -> exact self-cue/LCC
multiple past candidate search   -> Cycle225 list Gather / Cycle226 store-or-recompute
canonical edit wave              -> 기존 10M TOKEN/SHUFFLE ownership failure
semantic paraphrase matcher      -> binder/vector/support graph
whole conditional value coding  -> Cycle291 decoder side information
```

새 quantitative positive는 `paired edit-close value의 residual memory`다. 그러나 active GOAL의 semantic address·selective Read를
바꾸는 새 state invariant는 아니다.

## 9. 판정

```text
맞음:
  paired near-copy가 주어지면 insertion/deletion source를 order-optimal sublinear summary로 복원할 수 있다.
  explicit sync string 없이 content hashes로 edit residual alignment가 가능하다.

틀림:
  document exchange가 paired source를 corpus에서 스스로 선택한다.
  GLIM prefix-free grammar가 self-synchronizing code다.
  orthographic edit recovery가 곧 semantic paraphrase routing이다.

미확인:
  natural nonlocal semantic query의 고질량 부분이 GLIM bit edit distance에서 작고 controls에서는 크다.
```

최종 판정은

`NEW_EDIT_DOCUMENT_EXCHANGE_BOUND__SYNCHRONIZATION_STRINGS_ARE_ALREADY_CLOSED_AS_SUPPLIED_POSITION_CERTIFICATES__ONE_WAY_DOCUMENT_EXCHANGE_IS_A_REAL_CONDITIONAL_MEMORY_POSITIVE_BECAUSE_A_SPECIFIC_PAIRED_FILE_F_PRIME_WITH_EDIT_DISTANCE_AT_MOST_K_ALLOWS_RANDOMIZED_ORDER_OPTIMAL_O_K_LOG_N_OVER_K_BITS_OR_DETERMINISTIC_O_K_LOG_SQUARED_N_OVER_K_BITS_TO_RECONSTRUCT_F__THE_PROTOCOL_SOLVES_ALIGNMENT_AND_VALUE_RESIDUAL_INSIDE_AN_ALREADY_PAIRED_LITERAL_DOCUMENT_COUPLE_NOT_SELECTION_OF_ONE_SOURCE_AMONG_M_PAST_BLOCKS__UNKNOWN_PAIRING_STILL_REQUIRES_A_UNIQUE_CONTENT_CUE_SELECTOR_POSTING_SCAN_OR_LEARNED_MATCHER__FOR_CONSTANT_EDIT_FRACTION_THE_SUMMARY_IS_LINEAR_IN_N_AND_SEMANTIC_PARAPHRASE_HAS_NO_SMALL_EDIT_DISTANCE_GUARANTEE__GLIM_PREFIX_FREE_IS_NOT_SELF_SYNCHRONIZING_AS_THE_PERIODIC_00001_00010_LEGAL_PHASE_COUNTEREXAMPLE_SHOWS__MATCHED_CODEWORD_CONTROLS_SHARE_THE_CODEBOOK_AND_PRIOR_EDIT_WAVE_ALIGNMENT_EXPERIMENTS_GAVE_EQUAL_OR_BETTER_GAINS_TO_TOKEN_AND_SHUFFLE__DOCUMENT_EXCHANGE_REDUCES_PAIRED_LITERAL_VALUE_MEMORY_BUT_DOES_NOT_CREATE_SEMANTIC_ADDRESS_WRITE_OR_SELECTIVE_READ__NO_READY_CANDIDATE`

이다. 코드·학습·CPU/GPU를 실행하지 않는다.

## 10. 다음 비동형 관문

document exchange는 correct paired reference를 요구한다. 다음에는 **fuzzy extractor·secure sketch**가 noisy source/query
관측에서 같은 stable discrete key를 재생성해 two-sided address를 만들 수 있는지 감사한다.

```text
질문:
  Gen(w)->(R,P), Rep(w',P)->R 구조가 GLIM source/query 양쪽의 noisy surface에서
  vector 없이 같은 relation key를 만들고 helper P를 작은 global state로 합성할 수 있는가?

통과조건:
  helper P가 occurrence별 posting/ledger가 아님.
  query가 어느 P를 쓸지 supplied pointer 없이 결정함.
  natural semantic variation이 사전고정 metric radius 안에 high mass로 들어옴.
  TRUE가 matched controls보다 helper+exception+route total bits를 줄임.

즉시 폐쇄:
  occurrence마다 P 저장 -> helper ledger.
  literal edit-close만 복구 -> document exchange/self-cue.
  P 선택에 similarity search -> binder/vector/index.
```

## 1차 출처

- Bernhard Haeupler, *Optimal Document Exchange and New Codes for Insertions and Deletions*:
  https://arxiv.org/abs/1804.03604
- Bernhard Haeupler & Amirbehshad Shahrasbi, *Synchronization Strings: Codes for Insertions and Deletions Approaching the Singleton Bound*:
  https://arxiv.org/abs/1704.00807

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE37_COMPRESSED_HISTORY_INDEX_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE51_CONTENT_SYNCHRONIZED_LANDMARK_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE217_TWO_SIDED_ANCHOR_ROUTE_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE225_LIST_DECODED_GATHER_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE226_RECOMPUTE_OR_STORE_ROUTE_TRILEMMA_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE243_PARSER_LIFTED_FLOW_LEDGER_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE263_SYNC_TREE_CODE_NO_FREE_ANCESTRY_CERTIFICATE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE291_DECODER_SIDE_INFORMATION_PAIRING_ROUTE_BOUND_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE293_FINITE_LOOKAHEAD_DELAY_RELATION_SPAN_BOUND_2026-08-30.md`
- `GLIM4_01_CAUSAL_EDIT_WAVE_MEMORY_10M_SCOUT.json`
- `GLIM4_01_CANONICAL_GATED_ALIGNMENT_WAVE_10M_SCOUT.json`
- `GLIM4_01_CANONICAL_ANCHOR_SURVIVAL_MAP_500K.json`
