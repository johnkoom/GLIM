# GLIM4-P continuous search — Cycle 306

## 주제

straight-line grammar·LZ·RLBWT·string attractor·compressed self-index가 raw GLIM bitstream의 exact order를
sublinear physical bytes로 보존하면서 current semantic query까지 직접 지원하는가.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM 문자-비트 직접 치환과 합법 실행·조립을 보존하면서 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 만든다.

현재 미해결 병목:
  semilinear count state는 order를 버렸고 occurrence coordinates를 넣으면 ledger가 됐다.

후보의 직접 메커니즘:
  raw GLIM tape를 반복 substring DAG/grammar와 compressed index로 lossless 보존하고
  position·literal pattern access만으로 필요한 relation evidence를 읽는다.

직접 측정값:
  compressed grammar/index bytes, exact roundtrip, random access·pattern query latency,
  semantic query용 추가 index bytes, online Write·segment Compose 비용, TRUE/SHUFFLE/TOKEN.

성공 시 달라지는 것:
  count abstraction 없이 exact order를 보존하면서 memory가 corpus보다 sublinear하게 자란다.

범위 보존:
  exact storage backend와 semantic predictive state를 분리해 판정한다.
```

## 성공 원리에서 유도한 최강 가설

```text
성공 원리 A:
  LCC·SDTL처럼 exact result-preserving factorization만 사용한다.

성공 원리 B:
  GLIM codeword의 proper-part overlap과 corpus의 repeated substring을 공유하되 모든 physical bits를 센다.

사용하는 GLIM 근본 구조:
  canonical prefix-free codeword와 그 연결 bitstream 자체를 terminal alphabet으로 쓴다.

새 상태 불변량 후보:
  ordered GLIM history가 유도하는 smallest grammar/BWT runs/string-attractor positions.

고유 예측:
  TRUE GLIM stream에서 semantic relation evidence까지 controls보다 작은 grammar로 묶이고,
  current semantic query가 별도 relation ledger 없이 grammar를 직접 읽는다.

가장 싼 반례:
  literal substring access만 되고 entity/relation query에는 postings·binder가 필요하거나,
  incompressible history에서 grammar/index가 linear면 닫는다.
```

## 문헌상 실제 양성

straight-line program은 한 문자열만 생성하는 grammar DAG로 repeated substrings를 공유한다. grammar size가 `g`,
원문 길이가 `n`이면 원문을 풀지 않고도 grammar 근처 공간에서 random access가 가능하다. 반대로 grammar-compressed
random access에는 강한 query-time lower bound도 있어 압축과 임의 읽기가 공짜로 함께 오지 않는다.

- Chen·Verbin·Yu, *Data Structure Lower Bounds on Random Access to Grammar-Compressed Strings*:
  https://arxiv.org/abs/1203.1080

string attractor는 모든 distinct substring의 어떤 occurrence와 교차하는 positions 집합이다. LZ77, SLP,
run-length grammar, macro scheme 같은 여러 dictionary compressor를 하나의 repetitiveness measure로 연결하고,
compressed extraction과 literal pattern self-index의 기반이 된다.

- Kempa·Prezza, *At the Roots of Dictionary Compression: String Attractors*:
  https://arxiv.org/abs/1710.10964
- Navarro·Prezza, *Universal Compressed Text Indexing*:
  https://arxiv.org/abs/1803.09520

따라서 다음은 참이다.

```text
compressed State -> exact original order를 보존할 수 있다.
Read(i)           -> i-th bit/substring을 원문 전체 복원 없이 읽을 수 있다.
Read(P)           -> supplied literal bit pattern P의 occurrences를 compressed self-index로 찾을 수 있다.
```

이는 semilinear/Parikh count가 버린 order를 되살리는 real nonvector positive다.

## 로컬 완성 증거 — GLIM4-A/SDTL

이 방향은 가설만이 아니라 로컬에서 정확한 저장 backend로 이미 성공했다. SDTL은 64-bit GLIM histories의
63-bit overlap을 Matrix-SBWT로 공유하고 count/posterior를 별도 codec으로 저장했다.

| train | 기존 장부 | SDTL+value | 비율 | exact |
|---:|---:|---:|---:|---:|
| 1M | 35.69MB | 21.41MB | 59.97% | PASS |
| 10M | 145.16MB | 65.68MB | 45.24% | PASS |
| 50M | 350.44MB | 144.05MB | 41.11% | PASS |
| 100M | 504.18MB | 78.16MB | 15.50% | PASS |

100M은 live/absent 65,536 mixed address query에서 exact address+posterior p95 `6.533us`를 통과했다.
즉 raw GLIM overlap을 이용한 exact address/count ledger 압축은 실제 공학 성과다.

하지만 topology oracle에서 TRUE의 projected ratio는 `0.25023x`, SHUFFLE은 `0.24876x`, TOKEN은
`0.24663x`였고 TRUE topology는 best control보다 `0.58323 bit/live row` 더 컸다. 따라서 압축 자체는
canonical GLIM semantic ownership이 아니라 generic binary overlap storage였다.

## 결정적 정보 경계

### 1. exact order 보존은 semantic address birth가 아니다

compressed self-index가 직접 답하는 query는 position `i` 또는 supplied literal pattern `P`다.
일반 예측에 필요한 query는 다음처럼 다르다.

```text
position/literal query:  이 위치의 bit는 무엇인가? 이 bit pattern은 어디에 있는가?
semantic query:          현재 source/entity/relation/scope에 해당하는 과거 값은 무엇인가?
```

두 query 사이에는 entity recognition, coreference, predicate/argument binding, scope와 source identity가 필요하다.
이를 `semantic key -> compressed positions` postings로 추가하면 missing address binder ledger가 그대로 돌아온다.
grammar nonterminal에 semantic label을 붙여도 그 label의 학습·동일성·query constructor가 새 문제다.

### 2. 모든 exact tape가 sublinear하게 압축되지는 않는다

길이 `n`인 binary strings는 `2^n`개다. 길이 `m<n`인 binary descriptions는 모두 합쳐도 `2^m`보다 작은
수준이므로 대부분의 n-bit strings를 n보다 짧은 서로 다른 description으로 표현할 수 없다.

따라서 smallest grammar `g`, LZ phrases `z`, BWT runs `r`, attractor size `gamma`는 repetitive corpus에서는
작을 수 있지만 worst case에는 `Theta(n)`까지 자란다. irregular, rare, source-addressed fact는 반복 substring이
아니므로 semantic importance와 compressor의 반복성 목적은 일치하지 않는다.

### 3. GLIM bit의 내부 반복은 정보량을 없애지 않는다

canonical GLIM character code가 token/character와 injective이면 원 symbol sequence를 exact 복원할 수 있다.
codeword proper-part overlap은 address storage와 parser sharing을 줄일 수 있지만 corpus의 semantic entropy를
없애지 않는다. TOKEN/SHUFFLE도 같은 generic grammar/index를 쓸 수 있고, 실제 SDTL control에서 TRUE가 더
유리하지 않았다.

### 4. Compose는 저장자료구조 Compose다

두 SLP를 새 start rule로 concatenation하면 기존 grammars를 공유한 채 exact tape를 만들 수 있다. 그러나
반복 segment composition은 모든 child descriptions를 남기므로 total evidence size는 계속 자란다.

cross-boundary repeats까지 찾으려면 global recompression이나 dictionary/index merge가 필요하다. cross-boundary
literal patterns와 semantic bindings도 boundary context·positions·global IDs를 재조정해야 한다. SDTL Compose 역시
key별 count union, 최대 63-bit boundary replay와 topology rebuild다. 이는 associative semantic law가 아니라
exact storage rebuild다.

### 5. prediction과 Credit는 compressed tape 밖에 남는다

LZ/grammar universal coding에서 sequential probability를 유도할 수 있어도 dictionary/grammar가 data와 함께 자란다.
next-choice prediction에는 current context occurrence들의 branch counts, smoothing과 backoff가 추가로 필요하다.
compressed text를 매번 scan하지 않으려면 그 통계나 index를 저장해야 한다.

compression Credit는 repeated substring을 공유해 description length를 줄이는 방향이다. 미래 prediction error를 만든
semantic relation, source binding 또는 contradiction에 credit를 주는 법은 아니다. rare but decisive evidence는 lossless면
그대로 비용을 내고, lossy면 semantic query를 모른 채 버릴 수 없다.

### 6. LegalOutput은 분리 가능하지만 후보를 구하지 않는다

GLIM-C는 canonical prefix trie와 legal branch renormalization으로 `LegalOutput`을 exact하게 담당할 수 있다.
grammar/index는 이 계약을 깨지 않지만 joint next-choice law나 relation query를 공급하지 않는다.

## State / Write / Compose / Read / Credit / LegalOutput

```text
State:
  SLP/LZ/RLBWT/string-attractor self-index + GLIM-C state.
  exact ordered evidence를 보존하지만 size는 repetitiveness에 의존하고 worst-case linear다.

Write(address,value):
  raw bits는 append/update할 수 있다.
  semantic address와 value binding의 birth는 없다.

Compose(S_A,S_B):
  grammar concatenation은 exact하다.
  compact global recompression, cross-boundary index와 semantic identity merge는 bounded state law가 아니다.

Read(query,state):
  supplied position와 literal bit pattern은 읽을 수 있다.
  learned entity/relation/current semantic query에는 별도 recognizer·binder·postings가 필요하다.

Credit:
  compression gain과 literal next-symbol log loss는 정의 가능하다.
  semantic structure creation과 delayed causal credit는 정의되지 않는다.

LegalOutput:
  GLIM-C가 legal terminal mass와 exact decode를 담당한다.
```

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM codeword/proper-part overlap은 exact bit history의 주소압축과 legal decode에 실제 도움이 된다.
  semantic relation이 repeated literal substring과 같다는 보장은 없다.

형식 계약:
  lossless grammar/index는 exact order를 보존한다.
  position/literal query contract와 semantic query contract는 서로 다르다.

공학 경로:
  SDTL은 100M exact ledger를 15.50%로 줄인 완성 positive다.
  random access는 기존 장부보다 느렸고 matched binary 100M comparator는 미측정이다.

generic 부분:
  SLP, LZ, BWT runs, string attractor, compressed self-index, universal coding.

GLIM 고유분:
  canonical codeword, proper-part overlap, legal prefix execution, 63-bit history overlap.

미확인 주장:
  natural semantic query-answer relation이 canonical GLIM literal grammar에 직접 정렬되고 controls보다 작다.
```

## 전체 실패사 환원

Cycle37은 이미 같은 compressed-history-index state를 감사하고
`BLOCKED_REPEAT__COMPRESSED_LEDGER_IS_STILL_HISTORY_LEDGER`로 봉인했다. Cycle306의 새 사실은 이후 완성된
SDTL 1M·10M·50M·100M 결과가 **저장 positive를 실제 확인**했고 동시에 TRUE ownership failure까지 확인했다는 점이다.

```text
새 핵심 연산:
  없음. exact grammar/index compression과 literal random access다.

가장 가까운 과거 계열:
  Cycle37 compressed history index, Cycle272 universal prediction memory growth, GLIM4-A/SDTL.

같은 상태 불변량:
  compressed exact episodic tape/address-count ledger.

실패 원인:
  semantic address/query birth가 없고 worst-case state가 evidence와 함께 자란다.

실증 보강:
  SDTL storage는 크게 성공했지만 TRUE가 SHUFFLE/TOKEN보다 고유하게 작지 않았다.
```

## 최종 판정

`BLOCKED_REPEAT__GRAMMAR_COMPRESSED_ORDERED_TAPE_IS_EXACT_EPISODIC_LEDGER__SLP_LZ_RLBWT_STRING_ATTRACTORS_AND_COMPRESSED_SELF_INDEXES_CAN_PRESERVE_EXACT_ORDER_AND_SUPPORT_POSITION_OR_LITERAL_PATTERN_ACCESS_IN_SPACE_BOUNDED_BY_REPETITIVENESS__GLIM4_A_SDTL_EMPIRICALLY_COMPRESSED_THE_100M_EXACT_ADDRESS_POSTERIOR_BACKEND_FROM_504_18MB_TO_78_16MB_WITH_EXACT_READS__THIS_IS_A_REAL_NONVECTOR_EVIDENCE_PRESERVATION_AND_STORAGE_POSITIVE__MOST_N_BIT_STRINGS_REQUIRE_N_O_1_DESCRIPTION_BITS_AND_GRAMMAR_LZ_BWT_OR_ATTRACTOR_MEASURES_CAN_BE_THETA_N_SO_NO_UNIVERSAL_SUBLINEAR_EXACT_STATE_EXISTS__POSITION_OR_LITERAL_PATTERN_RANDOM_ACCESS_DOES_NOT_CREATE_ENTITY_SOURCE_RELATION_SCOPE_OR_CURRENT_SEMANTIC_QUERY_BINDINGS__A_SEMANTIC_TO_POSITION_INDEX_IS_THE_MISSING_BINDER_LEDGER__GRAMMAR_CONCATENATION_RETAINS_CHILD_DESCRIPTIONS_WHILE_GLOBAL_RECOMPRESSION_OR_INDEX_MERGE_IS_NOT_A_FIXED_COMPACT_SEQUENTIAL_COMPOSE__PREDICTION_STILL_REQUIRES_GROWING_CONTEXT_COUNTS_DICTIONARIES_OR_REPLAY_AND_COMPRESSION_CREDIT_OPTIMIZES_REPETITION_NOT_CAUSAL_SEMANTIC_RELATIONS__INJECTIVE_GLIM_RECODING_PRESERVES_INFORMATION_AND_SDTL_TRUE_TOPOLOGY_WAS_WORSE_THAN_SHUFFLE_AND_TOKEN_CONTROLS__GLIM_C_ONLY_SUPPLIES_LEGAL_OUTPUT__CYCLE37_ALREADY_SEALED_THE_SAME_STATE_ALGEBRA__NO_NEW_GLIM_OWNED_INVARIANT__NO_READY_CANDIDATE`

상태는 `BLOCKED_REPEAT__CYCLE37_CONFIRMED_BY_COMPLETED_SDTL__EXACT_ORDERED_LEDGER_ONLY`다.

코드·학습·CPU/GPU는 실행하지 않는다.

## 다음 비동형 방향 — Cycle 307

document spanner·regex formula·variable-set automaton이 raw GLIM 문자열에서 span tuples를 직접 추출해
`position/literal query -> relation tuple query` 간극을 메우는지 감사한다. supplied pattern/schema만 실행하거나,
coreference·semantic predicate 학습이 외부에 남거나, extracted tuples/postings가 occurrence ledger로 자라거나,
Compose가 cross-boundary spans와 global identities를 보존하지 못하면 즉시 닫는다.
