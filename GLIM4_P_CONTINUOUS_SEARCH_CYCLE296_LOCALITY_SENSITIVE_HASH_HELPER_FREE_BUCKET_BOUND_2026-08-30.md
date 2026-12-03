# GLIM4-P 연속탐색 Cycle 296 — locality-sensitive hash·helper-free bucket 경계

작성일: 2026-08-30  
상태: `NEW_HELPER_FREE_APPROXIMATE_BUCKET_POSITIVE__PRESPECIFIED_METRIC_AND_POSTING_LEDGER_REMAIN__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 0. GOAL 관문

Cycle295는 fuzzy extractor가 matching per-source helper `P_i` 없이는 stable key를 보장하지 않음을 확인했다. 이번에는
locality-sensitive hashing(LSH)이 exact robust-key의 연결성 붕괴를 확률적 collision gap으로 피하고, raw GLIM source와
later query가 per-record helper 없이 같은 approximate bucket을 독립 계산하는지 감사한다.

```text
활성 GOAL 병목:
  source Write와 later query Read가 동일 relation address를 외부 pointer 없이 재생성해야 함.

후보 직접 메커니즘:
  global public hash family H를 고정하고 source/query가 각각 h(x), h(q)를 계산,
  같은 bucket에서 relation value를 읽음.

직접 비용:
  near/far collision p1,p2, table 수 L, concatenation 길이 k,
  occupied buckets·posting/aggregate rows, false candidates, exceptions,
  TRUE/SHUFFLE/TOKEN total BPC와 같은 장치의 latency·RAM·power.
```

## 1. 문헌의 실제 양성: helper-free approximate two-sided address

Indyk·Motwani의 LSH family는 close pair가 far pair보다 높은 확률로 같은 bucket에 들어가게 한다. 거리형 표기로는 다음이다.

```text
d(x,y) <= r   => Pr_h[h(x)=h(y)] >= p1
d(x,y) >= cr  => Pr_h[h(x)=h(y)] <= p2
p1 > p2
```

fuzzy extractor와 다른 점은 중요하다. 모든 record가 같은 global hash family와 seed를 쓰므로 query가 source별 helper `P_i`를
먼저 선택하지 않아도 `h(q)`를 계산할 수 있다. 따라서 **helper-free probabilistic bucket agreement 자체는 실제 양성**이다.

그러나 이는 exact stable key가 아니다. near pair도 확률 `1-p1`로 갈라지고 far pair도 확률 `p2`로 충돌한다. exact
connectivity collapse를 없앤 대가는 false negative와 false positive다.

## 2. 표준 amplification의 보존-장부 교환

한 table의 key를 independent hash k개의 tuple로 만들면 다음과 같다.

```text
g(x) = (h1(x),...,hk(x))
near collision >= p1^k
far collision  <= p2^k
```

이를 L개 독립 table로 반복하면 near pair를 적어도 한 번 만날 확률은 다음이다.

```text
Recall_near >= 1 - (1-p1^k)^L
```

모든 bucket record를 후보로 확인하는 단순 구현에서 far item N개의 기대 후보 참조 수는 대략 다음이다.

```text
E[false candidate references] <= N * L * p2^k
```

`p2^k ~= 1/N`이 되도록 `k ~= log_(1/p2) N`을 잡고 near miss를 `delta` 이하로 만들면 표준적으로

```text
rho = ln(1/p1) / ln(1/p2)
L = Theta(N^rho * ln(1/delta))
```

가 된다. 고전 data structure의 대표 경계는 query `O(N^rho)` 계열과 space `O(dN+N^(1+rho))`다. modern multi-probe,
filtering, data-dependent scheme은 이 상수를·trade-off를 바꿀 수 있으므로 이것을 모든 ANN 자료구조의 보편 하한으로
과장하지 않는다. 이번 판정에 필요한 사실은 더 약하다.

```text
collision gap을 높은 recall과 낮은 candidate noise로 증폭하려면
여러 probe/table 또는 더 많은 search가 필요하며,
bucket에서 value를 반환하려면 bucket->record/value 상태가 필요하다.
```

고전 ANN처럼 bucket마다 임의의 점 하나만 남기면 approximate neighbor 하나는 반환할 수 있다. 하지만 GLIM prediction은
같은 bucket의 서로 다른 next-value 빈도와 provenance를 합쳐야 한다. 하나만 남기면 loss가 커지고, 전부 남기면 posting,
value histogram을 남기면 occupied-bucket histogram ledger가 된다.

## 3. GLIM bit에서 가능한 고정 hash family

### 3.1 Hamming bit sampling

길이 d의 binary code에서 무작위 bit coordinate 하나를 고르면 Hamming distance `Delta`인 두 code의 collision은 정확히

```text
Pr[h(x)=h(y)] = 1 - Delta/d
```

다. 이는 raw GLIM bit에 vector embedding 없이 적용할 수 있다. 하지만 보존하는 것은 **선택한 bit 위치의 literal Hamming
closeness**다. GLIM의 legal codeword와 proper-part는 orthographic structure를 주지만 다음을 보장하지 않는다.

```text
semantic paraphrase -> small raw-bit Hamming distance
동일 surface의 다른 context -> far Hamming distance
비국소 relation source/query -> high p1, unrelated pair -> low p2
```

closed vocabulary에서 full GLIM code는 token identity의 bijective encoding이므로 full-code Hamming LSH는 generic code-ID
geometry다. proper-part만 쓰면 글자 구조 공유는 생기지만 semantic relation law는 아직 없다.

### 3.2 shingle set·MinHash

Broder의 construction은 문서를 token shingle set `S(D,w)`로 바꾸고 Jaccard resemblance를

```text
J(A,B) = |S(A) intersection S(B)| / |S(A) union S(B)|
```

로 둔다. 같은 random permutation의 minimum sample이 양쪽 sketch에 공통일 확률은 이 resemblance다. 두 문서가 독립적으로
fixed-size sketch를 만들 수 있다는 것은 또 하나의 helper-free 양성이다.

그러나 shingle set은 literal fragment bag이다. 순서·role·source ownership을 잃고, GLIM-C를 써도 relation 의미가 아니라
surface overlap을 측정한다. Cycle75의 canonical partial fragment posting은 TRUE가 controls보다 약 `0.009771~0.012238 BPC`
나은 수준에 그쳐 `0.03 BPC` gate를 넘지 못했다.

### 3.3 edit/fuzzy hash

edit distance 또는 edit proxy를 쓰면 Cycle294 document-exchange와 Cycle75 surface retrieval 계열이다. near-copy pairing에는
유용하지만 semantic paraphrase와 long-range source choice의 metric ownership은 없다. GLIM prefix-free legality도
self-synchronization을 보장하지 않는다.

## 4. LSH가 만들지 않는 것: metric과 semantic address의 분리

LSH는 주어진 similarity를 빠르게 찾는 index다. similarity 자체를 발명하지 않는다.

```text
LSH가 보장하는 것:
  이미 d(x,q)가 작다고 정의된 pair의 collision probability를 높임.

LSH가 보장하지 않는 것:
  natural language에서 어느 source가 current query의 의미상 관련 source인지,
  어떤 raw GLIM feature distance가 next choice를 보존하는지,
  same surface/polysemy를 context별로 분리하는지.
```

따라서 fixed raw-bit/shingle metric을 쓰면 literal cache·fragment retrieval이다. semantic metric/hash를 학습하면 positive pair,
contrastive target, two-view binder, support graph 또는 learned partition이 필요하다. next-token loss만으로 discrete bucket을
학습해도 collision credit와 hard assignment 탐색이 새로 생기며, 성공하면 learned Boolean clause/program memory다. 이는 이미
감사한 partition learner·binder 실패군이고 GLIM 고유 성공원리가 자동으로 생기지 않는다.

`비트 hash이므로 무벡터`라는 사실만으로 충분하지 않다. 무엇을 near로 정의했는지가 의미의 본체다.

## 5. posting/aggregate 장부 경계

N개 occurrence를 L개 table에 쓰는 직접 state는 다음이다.

```text
State = {
  global hash seeds,
  table_l[bucket_key] -> record pointers or value counts,
  collision exceptions/provenance
}
```

source/query가 bucket key를 helper 없이 계산하더라도 key에서 value로 가는 mapping은 저장해야 한다.

```text
record posting:
  selective rerank 가능, reference 수가 표준 구현에서 O(NL).

bucket value histogram:
  parameter는 작게 유지할 수 있으나 occupied bucket 수가 data와 함께 증가,
  collision한 서로 다른 relation을 평균내어 point Read를 잃음.

fixed number of global buckets:
  state는 bounded지만 N 증가에 따라 collision/load가 증가,
  arbitrary new relation의 선택 읽기를 유지하지 못함.
```

즉 LSH는 거대 장부를 **빠르게 찾는 색인**으로는 좋다. 장부가 없어지는 것은 아니다. 사용자가 허용한 “큰 외장 빈도표 +
작은 parameter” 방향에는 공학 부품으로 들어갈 수 있지만, 그때의 핵심 연구 질문은 hash 자체가 아니라 GLIM-specific
metric ownership과 bucket mixing loss다.

## 6. Compose 경계

segment A,B의 table을 합치는 가장 직접적인 연산은 key별 posting union 또는 histogram addition이다.

```text
Compose_posting(S_A,S_B)[l,k] = S_A[l,k] concat S_B[l,k]
Compose_count(S_A,S_B)[l,k,v] = S_A[l,k,v] + S_B[l,k,v]
```

둘 다 associative하다. 그러나 posting은 occurrence-linear이고, count는 order·recency·instance ownership을 버린다. offset과
timestamp를 보존하면 provenance state가 다시 늘어난다. cross-boundary shingle을 exact하게 다루려면 각 segment의
`w-1` suffix/prefix interface도 필요하다.

따라서 LSH는 Compose 법칙을 망치지는 않지만, bounded state를 새로 증명하지도 않는다.

## 7. State/Write/Compose/Read/Credit/LegalOutput

```text
State:
  GLIM-C + public hash family/seeds + L bucket maps + value postings/histograms + exceptions.

Write(address,value):
  fixed metric feature x에서 g_l(x)를 helper 없이 계산하고 각 bucket에 value를 append/add 가능.
  semantic address는 metric feature 설계에 선행 의존.

Compose(S_A,S_B):
  bucket별 union/addition은 associative.
  exact selective state는 O(NL) reference 계열, bounded histogram은 ownership을 섞음.

Read(query,state):
  query가 같은 L keys를 독립 계산하고 candidate/value vote를 읽음.
  near miss와 far collision은 k,L,candidate verification의 trade-off.

Credit:
  fixed hash에는 learnable semantic credit가 없음.
  learned hash는 positive-pair/binder 또는 discrete partition credit 문제를 다시 요구.

LegalOutput:
  bucket value count를 GLIM-C legal branch distribution으로 exact normalize 가능.
```

## 8. 성공원리·근본·형식·공학 카드

```text
검증된 성공원리 A:
  source/query가 같은 public randomized function을 독립 실행하면 per-record helper 없이 approximate address에 합의 가능.

검증된 성공원리 B:
  p1>p2 collision gap은 multi-table amplification으로 recall/selectivity를 교환 가능.

검증된 성공원리 C:
  sparse bucket lookup은 full scan보다 빠른 외장 빈도표 접근법이다.

사용하는 GLIM 근본 구조:
  character-to-bit direct stream, legal boundary, proper-part orthographic sharing,
  bitwise hash와 legal branch count의 직접 실행.

형식 계약:
  near/far collision p1,p2, k-concatenation, L-table recall,
  posting/histogram state와 false-candidate 비용을 함께 계산.

공학 경로:
  packed bit extraction, integer hash, sparse bucket map, count saturation/quantization 가능.
  RAM에는 seeds만 세지 않고 bucket keys, values, postings, allocator overhead까지 포함.

generic 부분:
  LSH, MinHash, ANN amplification, hash table/posting list.

GLIM 고유분:
  raw character-bit legal/proper-part metric이 natural next-choice relation의 p1-p2 gap을 만들고
  TRUE에서만 total BPC를 controls보다 줄이는 부분.

미확인:
  그 GLIM-specific semantic collision gap이 실제로 존재한다는 주장.
```

## 9. 과거 실패 환원과 matched gate

```text
full-code identity hash          -> exact token/content cache
raw-bit Hamming sampling         -> orthographic distance
shingle MinHash                  -> fragment bag/surface retrieval
edit fuzzy hash                 -> paired near-copy/self-cue
semantic learned hash           -> binder/partition learner
per-bucket postings             -> sparse relation ledger/index
fixed bucket histogram          -> bag vote/mixing
multi-table amplification       -> repeated posting or multi-probe search
```

실험 후보로 올라가려면 code 작성 전에 최소한 다음 natural-data evidence가 필요하다.

```text
1. fixed GLIM bit/proper-part hash family를 완전 명시.
2. next-choice-relevant pair의 p1과 matched irrelevant pair의 p2를 blind held-out에서 측정.
3. TRUE collision routing이 SHUFFLE/TOKEN보다 total BPC >= 0.03 개선.
4. local predictor + exact suffix/cache 위 conditional residual도 >= 0.03 BPC.
5. occupied buckets, references, candidate checks, exceptions를 모두 포함한 state/read 비용 공개.
6. corpus scale 증가 시 gain이 유지되고 state가 literal relation ledger보다 작음.
7. 1M smoke 뒤 10M/50M은 사전 gate 통과 때만 진행.
```

현재 known fragment/edit evidence가 3번을 통과하지 못했고, 새 GLIM-specific semantic metric도 없다. 따라서 구현할 hypothesis가
아니다.

## 10. 최종 판정

```text
STATUS:
NEW_HELPER_FREE_APPROXIMATE_BUCKET_POSITIVE__PRESPECIFIED_METRIC_AND_POSTING_LEDGER_REMAIN__NO_READY_CANDIDATE

VERDICT:
LSH는 fuzzy extractor보다 한 단계 실제 진전이다. source와 query가 per-record helper 없이 같은 public hash를 실행해
approximate bucket에 합의할 수 있다. exact robust-key 연결성 붕괴도 probabilistic error를 허용해 피한다.

하지만 이것은 semantic address generator가 아니라 prespecified similarity index다. raw GLIM Hamming/edit/shingle distance는
literal surface를 보존하고, semantic metric을 학습하면 binder/partition 문제가 되돌아온다. 값을 읽으려면 bucket posting이나
value histogram 장부가 필요하며, 높은 recall/selectivity는 table/probe/search 비용과 교환된다. 기존 GLIM fragment 근거는
gate 미달이다.

READY_FOR_APPROVAL = NO
```

## 11. 다음 비동형 탐색

다음 Cycle297에서는 **correlated sampling/common public randomness**를 감사한다. source와 query가 metric point가 아니라 각각의
discrete predictive law `P,Q`만 갖고도 shared public randomness로 같은 relation key를 높은 확률로 뽑을 수 있는지 본다.

즉 LSH와 달리 prespecified point metric을 제거할 수 있는지 확인하되 다음이면 즉시 닫는다.

```text
P,Q가 dense probability vector면 vector disguise,
support/value table가 자라면 distribution ledger,
P,Q similarity를 만들려면 paired binder,
raw GLIM local future law만 쓰면 predictive-state/n-gram repeat.
```

## Sources

- Piotr Indyk, Rajeev Motwani, “Approximate Nearest Neighbors: Towards Removing the Curse of Dimensionality,” STOC 1998: https://doi.org/10.1145/276698.276876
- Rajeev Motwani, Assaf Naor, Rina Panigrahy, “Lower Bounds on Locality Sensitive Hashing,” SoCG 2006: https://theory.stanford.edu/~rinap/papers/lshlb.pdf
- Andrei Z. Broder, “On the Resemblance and Containment of Documents,” SEQUENCES 1997: https://doi.org/10.1109/SEQUEN.1997.666900
