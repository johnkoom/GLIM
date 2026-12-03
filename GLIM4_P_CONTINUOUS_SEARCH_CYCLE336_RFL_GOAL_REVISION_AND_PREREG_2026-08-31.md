# GLIM4-P 연속탐색 Cycle 336 — RFL 목표수정·무실행 사전등록

날짜: 2026-08-31  
후보: `RFL = Relational Frequency Ledger`  
판정: `READY_FOR_APPROVAL__CODE_AND_CPU_1M_ORACLE_ONLY`  
실행: 새 코드 0회, 학습 0회, CPU/GPU 실험 0회

## 1. 사용자 목표수정

```text
목표:
  말뭉치 전체의 단어·문맥·후속 관계빈도가 의미 증거를 만든다.
  GLIM은 의미를 비트모양에서 발명하지 않고, 그 관계장부의 주소·공유·압축·조회와
  합법 출력에 canonical 한글 실행비트를 끝까지 사용한다.

반드시 지킬 것:
  초성·중성·종성·합법 choice·글자경계 보존,
  비벡터 관계빈도 기억,
  State/Write/Compose/Read/Credit/LegalOutput,
  TRUE/SHUFFLE/TOKEN,
  parameter와 key/index/payload/working-set의 분리 회계.

하면 안 되는 것:
  GLIM 비트거리 자체를 의미로 주장,
  HCTW·DCL V2·ELCC·suffix/cache·CCTC 출력브리지의 수리판,
  파라미터만 작다는 이유로 총효율 승리 주장,
  1M 전 10M·50M·100M 또는 GPU 실행.

이번에 허가된 범위:
  목표 문서 수정과 코드 전 계보·수학·공학 감사.
```

권위 목표는 수정된 `GLIM_DEFAULT_GOAL.md`다. 런타임의 기존 HCTW 포함 BLOCKED 목표는
목표 도구가 미완료 목표 교체를 거부해 상태값만 남아 있으며, 이를 달성했다고 거짓 종료하지 않는다.

## 2. 수정된 핵심 전제

이전 Cycle333~335의 blocker는 raw GLIM proper-part가 semantic equation·cover·wire·query route를
스스로 낳아야 한다고 요구했다. 이 요구는 이번 목표에는 과도했다.

```text
관계의 근거     = 말뭉치에서 관측한 방향·거리별 단어 공동빈도와 조건부 후속빈도
GLIM의 소유분   = 한글 word program의 가역 주소, 부분경로 공유, exact compiler와 legal output
공학의 판정대상 = 같은 관계값을 보존할 때의 총 bytes·lookup·build cost
```

따라서 occurrence relation을 저장하는 것 자체는 허용한다. 다만 그것을 고정크기 사고상태라고
부르지 않고 큰 외장장부로 정확히 회계한다.

## 3. 성공 원리에서 후보까지

### 보존할 양성

1. `GLIM3-246A`는 정수 초과공기만으로 실수 PPMI 정확도를 `0.03%p` 안에서 보존했고,
   이진/생횟수 기준을 `+9.63/+10.37%p` 이겼다. 의미관계의 본체가 벡터가 아니라 관측 횟수와
   주변량이라는 직접 증거다.
2. `GLIM3-104F`는 exact word transition에 corpus-context 이웃을 더해 희귀 next-word 후보 회수를
   exact-only보다 `+2.558%p`, strongest matched control보다 `+2.090%p` 높였다.
3. `GLIM3-104I`는 그 transfer를 exact word merge 없이 최대 4개 pointer로 무손실 재구성했고,
   25M에서 materialized transfer 대비 전체 system ratio `0.6861`을 달성했다.
4. LCC와 SDTL/RPPER는 확률을 바꾸지 않는 compiler 불변량으로 100M 장부를
   `504,175,185 B -> 78,156,364 B`로 줄이고 exact mixed read를 통과했다.

### 실패에서 지킬 경계

- `104J`는 whole-word identity, 순서, 종결, count evidence를 첫글자 다수결로 버려 BPC가
  `+0.012263` 악화했다. RFL은 완전한 단어 row와 count를 보존한다.
- `104G/H`는 전역 atom dictionary로 target subset을 복제 압축했으나 최대 절감이 작고 정의비용이 컸다.
  RFL은 atom을 만들지 않고 인접 row의 copy/residual과 within-row gap을 exact 부호화한다.
- Cycle90 quotient는 여러 row가 같은 값을 가진다고 가정하고 예외를 저장했다. RFL은 row를 합치지 않아
  arbitrary relation value를 잃지 않는다.
- CCTC 393~405는 관계점수를 unrelated hidden/다음글자 값에 직접 붙였다. RFL의 value는 처음부터
  그 source 뒤에서 실제 관측된 **완전한 next-word count row**다.
- SDTL은 64-bit suffix의 63-bit de Bruijn overlap을 압축했다. RFL은 word-relation graph의
  vertex order와 adjacency-list similarity를 압축하므로 상태 불변량이 다르다.

## 4. 새 상태 불변량

```text
동일한 exact word-relation multigraph G=(V,E,count)를 유지한 채,
V를 canonical GLIM word-program 순서로 놓고
각 adjacency row를 가까운 이전 row의 copy mask + residual gaps로 부호화한다.

Decode(RFL_TRUE) = Decode(RFL_SHUFFLE) = Decode(RFL_TOKEN) = G
```

GLIM 순서가 실제로 의미가 있으려면 같은 stem·활용·형태를 공유하는 word program들이 가까워지고,
그들의 corpus-learned successor rows도 더 많이 겹쳐야 한다. 의미값은 corpus가 만들고 GLIM은
그 값의 반복 배치를 압축한다.

reference-based graph compression에서 정점 순서가 gap과 인접 row 유사도를 바꿔 압축률을 크게
바꿀 수 있다는 원리는 기존 연구로 확인된다. 이 원리는 generic이며, GLIM 소유권은 canonical 순서가
matched controls에서 실제 byte 이득을 낼 때만 인정한다.

## 5. 여섯 메커니즘

```text
State:
  canonical GLIM word-program trie + word terminal rank
  + 방향·거리별 exact relation rows
  + bounded previous-row reference, copy mask, residual target gaps, exact count payload
  + unigram/escape row와 GLIM-C legal compiler.

Write(address,value):
  deterministic word boundary에서 source/target의 GLIM program terminal을 주소로 삼아
  direction·distance-bin별 uint count를 증가한다. 의미가 아니라 관측 빈도를 쓴다.

Compose(S_A,S_B):
  동일 GLIM terminal의 count를 정수 덧셈하고, window 폭만큼의 A-tail/B-head word program으로
  cross-boundary pair를 한 번 재생한다. freeze 뒤 canonical vertex order로 다시 compile한다.
  따라서 raw count summary에서 결합적이고 exact하다.

Read(query,state):
  현재 word/context의 GLIM terminal에서 relation row를 point-read하고,
  104F/I의 최대 4개 corpus-context pointer가 제시하는 complete next-word rows만 추가 읽는다.
  첫글자 plurality나 hidden-vector feedback은 없다.

Credit:
  관측 next-word의 integer conditional likelihood다. exact row와 transfer row의 결합은
  train-only calibration 구간에서 두 expert의 누적 log likelihood로 정한 Bayes weight 하나만 쓴다.

LegalOutput:
  known next-word categorical mass와 ESC mass를 합 1로 만든 뒤,
  선택된 word terminal의 canonical GLIM character programs를 forced execution한다.
  ESC는 기존 GLIM-C/LCC character stream으로 들어간다. 모든 emitted character는 legal하며
  raw-text BPC는 word 선택 bits를 원문 글자 수로 나눠 계산한다.
```

합성 반례는 cross-boundary word pair를 누락하는 경우다. A-tail/B-head 재생이 없으면
`S(A++B) != Compose(S(A),S(B))`가 되므로 전수 toy에서 반드시 잡는다.

구별성은 동일 unigram이지만 `current word -> next word` count row가 다른 두 history에서
`Read`가 다른 complete-word distribution을 반환하는지로 검사한다.

## 6. TRUE/SHUFFLE/TOKEN 및 추가 대조

```text
TRUE:
  canonical C/J/T choice와 character/word boundary를 보존한 program order.

SHUFFLE:
  word frequency, word-character length, codeword-length multiset을 맞춘 program permutation.

TOKEN:
  frequency-rank word ID + exact UTF-8 lexicon + 같은 graph codec과 같은 relation counts.

COMMUNITY:
  관계그래프 자체에서 얻은 generic ordering + 그 ordering metadata.
  GLIM이 generic graph reordering보다 낫다는 과장은 이 대조로 막는다.
```

네 arm의 decoded relation rows, next-word probability와 heldout target loss는 byte-exact/`1e-12`
범위에서 같아야 한다. 첫 1M oracle의 GLIM 소유 측정값은 품질이 아니라 **같은 G의 total bytes와 read**다.

## 7. 1M CPU oracle 사전문턱

입력:

```text
D:\글림파일들\GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz
SHA-256 ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015
train prefix 1,000,000 characters
validation은 고정 2,000,000 중 사전고정 slice
GPU 0회
```

성공 문턱:

1. cache/vocabulary SHA와 GLIM C/J/T roundtrip 오류 `0`.
2. direct build 대 2/3/5 segment Compose의 edge key/count 전수 exact.
3. 네 arm decode 결과와 conditional probabilities 최대오차 `<=1e-12`.
4. legal mass 오차 `<=1e-10`, target outside `0`, finite 전부 참.
5. 104F/I transfer의 next-word recall이 exact-only보다 `>=+0.5%p`이고 matched label control보다
   `>=+0.5%p`.
6. RFL complete-word Bayes read가 exact-row-only보다 raw-character 환산 `>=0.03 BPC` 개선.
7. TRUE total deployed bytes가 SHUFFLE와 TOKEN 각각 `<=0.90x`.
8. TRUE가 COMMUNITY보다 크더라도 `<=1.10x`이고, order metadata+build time을 포함한 종합비용에서
   하나 이상의 우위가 있어야 한다.
9. warm p95 complete-row read `<=15 us`, peak working set `<536,870,912 B`, disk `<268,435,456 B`,
   elapsed `<=600 s`.

즉시 중단:

- exactness·합법질량·Compose 하나라도 실패.
- transfer 품질 문턱, `0.03 BPC`, TRUE byte ownership 중 하나라도 실패.
- reference window, distance bin, expert weight, ordering, vocabulary cap, seed를 결과 뒤 바꿔 재시험.

## 8. 코드 승인 뒤 실행할 정확한 명령

아직 파일은 만들지 않았다.

```powershell
& 'D:\글림파일들\.python312\python.exe' -X utf8 `
  'D:\글림파일들\GLIM4_P_RFL_TRUE_SHUFFLE_TOKEN_1M_ORACLE.py' `
  --cache 'D:\글림파일들\GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz' `
  --train-chars 1000000 `
  --result 'D:\글림파일들\GLIM4_P_RFL_1M_ORACLE_RESULT_20260831.json'
```

예상 산출물:

- `GLIM4_P_RFL_TRUE_SHUFFLE_TOKEN_1M_ORACLE.py`
- `GLIM4_P_RFL_1M_ORACLE_RESULT_20260831.json`
- `GLIM4_P_RFL_1M_VERDICT_2026-08-31.md`

1M 통과 전 10M·50M·100M, Transformer 재학습, GPU는 열지 않는다.

## 9. 판정

```text
맞음:
  의미관계는 corpus frequency가 만든다.
  GLIM은 같은 관계그래프의 exact key/order/compiler로 남을 수 있다.
  104F/I는 whole-word relation transfer와 bounded pointer에 직접 양성 증거가 있다.

틀림:
  GLIM 모양이 semantic edge를 만든다.
  parameter가 작으면 total model도 자동으로 작다.
  graph compression 자체가 GLIM 발명이다.

미확인:
  canonical GLIM vertex order가 matched TOKEN/SHUFFLE보다 relation graph를 10% 이상 줄인다.
  complete-word probability read가 1M에서 exact row보다 0.03 BPC 이상 좋아진다.
```

최종 판정은 `READY_FOR_APPROVAL__CODE_AND_CPU_1M_ORACLE_ONLY`다. 이번 `ㄱㄱ`는 목표수정과
이론감사에 사용했고, 코드·CPU 실행 승인은 재사용하지 않는다.

## 10. 외부 근거

- Boldi, Vigna, *The WebGraph Framework I: Compression Techniques*:
  https://vigna.di.unimi.it/ftp/papers/p595-boldi.pdf
- Floros et al., *Algebraic Vertex Ordering of a Sparse Graph for Adjacency Access Locality and Graph Compression*:
  https://arxiv.org/abs/2408.08439
- Dubuisson, *Community-Aware Vertex Ordering for Reference-Based Graph Compression*:
  https://arxiv.org/abs/2605.21510

## 11. 내부 근거

- `GLIM_DEFAULT_GOAL.md`
- `GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
- `GLIM3_104F_돌파후보_판정.md`
- `GLIM3_104F_I_최종돌파판정.md`
- `GLIM3_104J_결과판정.md`
- `GLIM3_246A_정수공기초과_연결학습_분리겹_판정.md`
- `GLIM4_A_SDTL_FINAL_ALGORITHM_SPEC_2026-08-30.md`
- `GLIM4_A_SDTL_RPPER_TRUE_100M_INTEGRATION_VERDICT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE67_SPARSE_RELATION_GRAPH_QUERY_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE90_STRUCTURED_JAMO_LEDGER_QUOTIENT_2026-08-29.md`
