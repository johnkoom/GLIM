# GLIM4-P continuous search — Cycle 323

작성일: 2026-08-30  
후보명: `GLIM4-P/BISR` — Bitset Inverted Selector Router  
판정: `READY_FOR_APPROVAL__CPU_TRAIN_ONLY_ORACLE_REQUIRED`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU_OR_GPU = NOT_RUN
FRESH_USER_APPROVAL = REQUIRED
```

## 1. 활성 GOAL 카드

```text
활성 GOAL:
  raw GLIM 문자-비트와 legal execution/composition을 끝까지 보존하면서
  동적 address-value 관계를 쓰고 current query가 필요한 과거만 선택 읽는
  GLIM 고유 일반 예측 알고리즘 후보를 만든다.

현재 결손:
  SDTL/RPPER로 exact State, Write, address navigation과 value Read는 해결됐지만
  semantic/predictive Select(query, ledger)가 없다.

후보의 직접 메커니즘:
  모든 과거 evidence row는 무조건 exact하게 쓰고, paired Boolean route 하나가
  source-row predicate와 current-query predicate를 같은 route ID로 묶는다.
  query half가 켜지면 source half의 inverted bitset만 읽는다.

직접 측정값:
  heldout BPC, nonlocal covered mass, candidate-set 크기, source/query/value 절제,
  TRUE/SHUFFLE/TOKEN margin, route bits, ledger bits, CPU wall-time와 RAM.

성공 시 달라지는 것:
  과거 Write를 먼저 맞혀야 하는 순환을 제거하고, raw GLIM bit에서 태어난
  paired selector가 exact evidence ledger의 bounded row subset을 직접 읽는다.

범위 보존:
  응용·외부 parser·pretrained model·embedding·teacher 없이 natural next-choice만 쓴다.
```

## 2. 성공 원리에서 유도

### 검증된 양성 A — exact evidence 보존

100M SDTL→RPPER는 41,313,682개 exact posterior row를 78,156,364 B에 보존했고
address+posterior query p95 `6.533 us`를 통과했다. 따라서 `장부가 커서 불가능`은 이미
틀렸다. 저장과 exact key Read는 해결된 부품이다.

### 검증된 양성 B — Boolean clause birth

Tsetlin automata는 고정 binary literal vocabulary에서 conjunction을 local include/exclude
update로 학습할 수 있다. Cycle321의 결손은 clause 자체가 아니라 dynamic evidence memory가
없다는 점이었다.

### 검증된 양성 C — predictive Credit

Tsetlin RL은 fixed binary state/action 문제에서 bootstrap과 multi-step TD target을 clause에
전파할 수 있다. BISR는 더 단순하다. 모든 row를 무조건 쓰므로 learned Write action이 없고,
선택 route가 현재 legal prediction을 바꾸는 즉시 next-choice log-loss로 Credit를 받는다.

### 새 외부 경계가 지지하는 방향

2026 memory-model 연구는 causal next-token objective만으로 압축 memory가 임의 입력정보를
잘 보존하지 않으며 reconstruction objective가 정보보존을 크게 높인다고 보고했다. BISR는
압축 hidden에 보존을 맡기지 않고 raw evidence row를 exact write한다.

- https://arxiv.org/abs/2602.13466

ICLR 2026의 single-vector retrieval 하한은 margin을 두고 모든 top-k subset을 실현하려면
embedding dimension이 query-result 조합 수와 함께 커져야 함을 보였다. BISR는 query와 row를
한 실수벡터로 접지 않고 Boolean posting-set 자체를 읽는다.

- https://arxiv.org/abs/2508.21038

이 두 결과는 BISR 성공 증명이 아니다. `정보를 먼저 버리는 압축 state`와 `single-vector
geometry`를 피해야 한다는 설계 근거다.

## 3. 새 상태 불변량

> BISR의 route `r`은 하나의 paired clause ID다. source half `S_r`가 exact evidence rows의
> bitset을 만들고 query half `Q_r`가 오직 그 bitset을 활성화한다. row address와 observed
> value는 끝까지 분리되고, 어떤 row도 learned vector key로 치환되지 않는다.

```text
P_r = { i : S_r(source_features_i) = 1 }
R(q) = { r : Q_r(query_features_q) = 1 }
C_r(q) = P_r intersect causal_prefix_rows(q)
```

GLIM part equality가 variable literal이면 current query의 raw bit가 값을 bind하고 해당
source posting을 직접 고른다. 예를 들어 query coda bit가 1이면 `SrcCodaBit=1` posting을,
0이면 `SrcCodaBit=0` posting을 고른다. 이는 실수 거리나 top-k 내적이 아니다.

## 4. 알고리즘

### 4.1 raw event와 row

입력은 GLIM-C의 `(choice_state, observed_branch, boundary)` 사건뿐이다. token ID나 embedding을
만들지 않는다. 각 과거 legal choice `i`의 branch를 관측한 뒤 다음 row를 append한다.

```text
row_i = (
  occurrence_id_i,
  source GLIM choice/boundary literals before i,
  observed legal branch value_i,
  document-local causal time_i
)
```

`occurrence_id`는 의미 ID가 아니라 exact evidence provenance다. learned write gate는 없다.

### 4.2 paired route clause

route `r`은 두 Boolean 절반을 갖는다.

```text
S_r = conjunction of source-row GLIM literals
Q_r = conjunction of current-query GLIM literals
```

허용 atom은 raw GLIM choice bit, choice-state/role, boundary, bounded dyadic causal offset와
source-query same/complement bit뿐이다. 의미 역할, 형태소 tag, parser edge, decoded word ID는
허용하지 않는다. conjunction 크기와 route 수는 사전 고정 상한을 가진다.

source half는 inverted bitset으로 materialize한다. query half가 켜지면 causal past와
intersect하고 value bitset과 popcount해 branch count를 얻는다.

```text
n_(r,b)(q) = popcount(C_r(q) AND ValueBitset_b)
p_r(b|q)   = (n_(r,b) + 1/2) / (n_(r,0)+n_(r,1)+1)
```

route posterior들은 base exact predictor와 nonnegative mixture로 결합한다.

```text
p(b|q) = normalize(w_0 p_base(b|q) + sum_[r in R(q)] w_r p_r(b|q))
```

### 4.3 route birth와 Credit

candidate route는 source/query 양쪽 literal include/exclude state를 함께 가진다. route를 따로
학습한 뒤 억지로 pairing하지 않는다. current target `y_t`에서 route를 뺐을 때의 prequential
legal log-loss 변화로 전체 pair 하나를 reward/penalty한다.

```text
credit_t(r)
  = log p_with_r(y_t) - log p_without_r(y_t)
  - lambda_bits * route_description_bits
  - lambda_work * touched_posting_words
```

source half만, query half만, mixture weight만 따로 승격하지 않는다. train fold에서 태어난
route와 weight를 동결한 뒤 heldout 문서에서 평가한다.

## 5. 여섯 메커니즘

```text
State:
  exact causal evidence rows + raw-literal inverted bitsets + paired route bank
  + route weights + GLIM-C state.

Write(address,value):
  모든 관측 branch를 occurrence provenance와 분리해 exact append.
  learned semantic write decision은 없으므로 잘못된 write-credit 순환도 없음.

Compose(S_A,S_B):
  row columns와 postings를 offset-disjoint concatenate하고 bitwise OR.
  bounded cross-boundary feature fringe만 replay.
  fixed route bank에서 associative exact composition을 검사.

Read(query,state):
  Q_r가 현재 raw GLIM context에서 route ID를 켜고, 같은 ID의 source posting만
  causal mask와 intersect해 bounded candidate 또는 exact aggregate를 읽음.

Credit:
  route pair의 leave-one-route-out legal next-choice log-loss와 MDL/work penalty.
  사용되지 않은 route/write에는 credit를 보내지 않음.

LegalOutput:
  각 GLIM-C legal branch에서 KT posterior mixture를 계산.
  forced branch 확률 1, illegal branch 0, character joint mass error <= 1e-10.
```

## 6. 과거 실패와의 비동형성

| 과거 계열 | 같은 점 | BISR의 상태대수 차이 |
|---|---|---|
| BREM58 | 과거 row를 current query로 읽음 | learned vector/Hamming top-k가 없고 exact raw postings+Boolean set Read |
| TUSCAM/SymbolicLight | bit/CAM memory | 단일 current-key distance가 아니라 paired source/query clause ID |
| Cycle111/321 Tsetlin | Boolean clause learning | global predictor만이 아니라 exact dynamic evidence ledger를 clause가 선택 |
| Cycle322 Tsetlin RL | predictive Credit | supplied action/MDP가 없고 route의 현재 NLL 효과를 직접 학습 |
| fixed K paired slots | Write/Read clause pairing | every-row exact Write라 slot collision·write gate·last-writer credit가 없음 |
| SDTL/RPPER | exact evidence storage/read | exact key equality 밖의 learned query-dependent posting selection을 추가 |
| RAPI | raw proof와 legal output | recursive predicate/arity/program 열거 없이 depth-1 paired selector만 학습 |
| AIA 1M 구현 | sentence-wide pair feature | occurrence value를 보존하고 query half가 특정 posting set만 읽음 |

가장 중요한 차이는 `write route도 동시에 맞혀야 한다`는 기존 순환을 버린 것이다. 저장비를
지불해 모든 evidence를 보존하고, 학습 문제를 `어느 row subset을 읽을 것인가` 하나로 줄인다.
이는 사용자가 승인한 `큰 장부 + 작은 parameter` 방향과 일치한다.

## 7. 남아 있는 위험

1. paired clauses가 generic surface context만 학습하면 TOKEN도 동일하게 이긴다.
2. source posting이 너무 크면 selective Read가 아니라 전수 count가 된다.
3. clause 수가 늘어 관계 incidence를 그대로 암기하면 route bank가 새 장부가 된다.
4. GLIM proper-part 관계가 자연 비국소 next-choice에 약하면 TRUE ownership이 다시 작다.
5. packed bitset scan이 dense GPU보다 빠르다는 보장은 없으며 첫 판은 CPU만 본다.

따라서 현 단계 판정은 알고리즘 성공이 아니라 **실행 가능한 비동형 후보의 사전등록 가능**이다.

## 8. 1M CPU train-only oracle

새 승인이 오면 전체 학습기를 만들지 않고 route 존재성 oracle 하나만 구현한다.

```powershell
py -X utf8 GLIM4_P_BISR_1M_ORACLE.py `
  --cache GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz `
  --train-chars 1000000 `
  --eval-chars 200000 `
  --max-routes 256 `
  --max-literals-per-half 3 `
  --max-candidates 32 `
  --hard-time-limit-sec 7200 `
  --output glim4_p_bisr_1m_oracle_results.json
```

예상: CPU `20~120분`, peak RAM `<=16GiB`, GPU `0`. cache가 raw causal choice events와
document boundaries를 exact하게 복원하지 못하면 다른 자료로 우회하지 않고
`BLOCKED_INPUT_CONTRACT`로 끝낸다.

생성 산출물:

```text
GLIM4_P_BISR_1M_ORACLE.py
glim4_p_bisr_1m_oracle_results.json
GLIM4_P_BISR_1M_ORACLE_VERDICT_2026-08-30.md
```

## 9. matched arms와 절제

```text
BASE:
  같은 split의 exact local GLIM-C posterior. route 없음.

TRUE:
  canonical raw GLIM choice/role/part literals.

SHUFFLE:
  codeword length, frequency band, choice exposure, row/value count를 보존한
  character-to-program assignment shuffle.

TOKEN:
  same codeword multiset와 같은 literal/route/ledger budget을 가진 whole-symbol control.

QUERY_REMOVE:
  Q_r를 항상 켜 source-only broadcast로 바꿈.

SOURCE_DERANGE:
  source posting을 document 안에서 빈도대 보존 permutation.

VALUE_PERMUTE:
  row address/posting은 유지하고 value bitset만 permutation.
```

모든 route 생성·선택·threshold는 train에서만 정하고 eval 전에 동결한다.

## 10. 성공 문턱

다음을 전부 통과해야 full 1M 구현 또는 10M을 다시 제안할 수 있다.

```text
integrity:
  pretrained model/embedding/parser/teacher/token ID = 0
  train/eval leak = 0
  causal future-row read = 0
  scalar/packed candidate and count mismatch = 0
  legal mass error <= 1e-10
  registered Compose mismatch = 0

mechanism:
  surviving paired routes >= 1
  nonlocal covered eval choice mass >= 5%
  median selected rows in [1,32], p95 <= 256
  QUERY_REMOVE gain <= 20% of TRUE gain
  SOURCE_DERANGE gain <= 20% of TRUE gain
  VALUE_PERMUTE gain <= 20% of TRUE gain

quality:
  TRUE - BASE >= +0.05 BPC
  TRUE - SHUFFLE >= +0.03 BPC
  TRUE - TOKEN >= +0.03 BPC
  document bootstrap 95% CI low > 0 for both ownership margins

engineering:
  elapsed <= 7200 sec
  peak RAM <= 16 GiB
  route parameter bytes, base ledger bytes, posting bytes를 분리 보고
  touched posting words와 read latency p50/p95 보고
```

## 11. 즉시 중단 문턱

하나라도 성립하면 BISR 계열을 닫고 route 수, clause 길이, offset, threshold, seed를 바꿔
재시험하지 않는다.

```text
paired route 0
nonlocal covered mass < 5%
TRUE-BASE < 0.05 BPC
TRUE-SHUFFLE 또는 TRUE-TOKEN < 0.03 BPC
절제 하나라도 TRUE gain의 20%보다 많이 보존
candidate rows가 bounded gate를 초과
route bits + postings가 exact ledger 대비 의미 없이 폭증
time/RAM/input/integrity gate 실패
```

## 12. 최종 판정

```text
판정: READY_FOR_APPROVAL
채택 성공 원리:
  exact evidence preservation + address/value separation + query-selective Read
  + used-path Credit + legal joint output.

새 메커니즘:
  every-row exact Write 뒤 paired source/query Boolean clause ID가 inverted bitset을
  선택하는 route birth.

GLIM 고유분:
  raw canonical part/choice relations이 같은 budget의 SHUFFLE/TOKEN보다 더 짧은
  selector와 더 낮은 heldout BPC를 만드는 부분만 인정.

실행 상태:
  코드·학습·CPU/GPU 모두 미실행. 새 사용자 승인 필요.
```

