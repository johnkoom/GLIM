# GLIM4-P 연속탐색 Cycle 107 — AIA-RAPI 단일후보 사전등록

작성일: 2026-08-29  
후보명: `GLIM4-P/AIA-RAPI` — Allomorphic Internal Auxiliary + Reversible Autoencoding Predicate Induction  
판정: `READY_FOR_APPROVAL`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
USER_FRESH_APPROVAL = REQUIRED
```

## 사용자 지시 잠금

```text
목표:
  GLIM 문자-비트와 합법 실행이 사라지지 않은 채 raw corpus에서 동적 관계를
  학습·보존·선택 읽는 일반 예측 알고리즘 후보 하나를 만든다.

반드시 지킬 것:
  과거 실패를 재실험하지 않는다.
  vector/pretrained model/embedding/teacher를 쓰지 않는다.
  State/Write/Compose/Read/Credit/LegalOutput과 TRUE/SHUFFLE/TOKEN을 모두 감사한다.

하면 안 되는 것:
  조사 역할표, 형태소분석기, parser, dependency, 외부 schema를 입력으로 공급한다.
  suffix 자체 복원이나 작은 local gain을 일반 의미 성공으로 확대한다.
  READY 판정만으로 코드·학습·GPU를 실행한다.

이번에 허가된 범위:
  이론감사와 사전등록까지. 코드/CPU smoke도 아직 미승인이다.
```

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM의 문자-비트 직접 치환과 합법 실행·조립 구조가 일반 벡터 임베딩의 전처리
  장식으로 소실되지 않으면서, 말뭉치의 동적 의미·문맥 관계를 학습·보존·선택
  읽기하는 GLIM 고유 일반 예측 알고리즘 후보를 도출한다.

현재 미해결 병목:
  vector geometry나 supplied schema 없이 raw GLIM occurrence에서 재사용 가능한
  symbol/address와 미래 query 관계를 동시에 태어나게 하는 Write.

직접 메커니즘:
  GLIM 종성 proper-part C를 관측 internal auxiliary로 삼아, C에 따라 교대하지만
  future law Y는 같은 surface suffix들을 latent function Z로 묶는다. Z occurrence를
  술어에 미리 붙이지 않고 모든 미래 legal site에 대한 closed RAPI causal certificate로
  만들어 next-choice credit이 유효 scope만 남긴다.

직접 측정값:
  pair reconstruction, heldout future BPC, nonlocal proof mass, raw-leaf necessity,
  TRUE/SHUFFLE/TOKEN margin, rule/ledger bytes, search groundings, wall-time/RAM.

성공 시 달라지는 것:
  RAPI의 비어 있던 raw natural abstraction oracle가 최초로 채워지고, parser 없는
  relation Write와 selective legal Read가 하나의 실행증명으로 연결된다.

목표 밖 우회가 아닌 근거:
  응용·분류·오타 과제가 아니라 동일 natural next-choice loss만 판정한다.
```

## 성공 원리에서 메커니즘까지

```text
검증된 성공 A:
  GLIM4-01/LCC — canonical choice stream과 legal grammar를 그대로 보존하면 raw bit
  예측과 exact output normalization이 가능하고 TRUE ownership도 존재한다.

지지 원인 A:
  GLIM proper-part/choice를 vector 이전에 버리지 않고 실제 계산 leaf로 유지한다.

검증된 성공 B:
  mLSTM/PLSB 및 explicit-definition ledger — 주소와 내용을 분리하고 현재 query로
  필요한 관계를 읽으면 먼 정보 운반·exact inverse replay가 가능하다.

지지 원인 B:
  관계 occurrence와 proof를 평균상태에 섞지 않고 선택적으로 읽는다.

아직 없던 능력:
  raw 자연문에서 의미기호·주소·query를 외부 parser 없이 자생시키기.

새 메커니즘:
  coda-conditioned allomorph의 `surface change + future-law invariance`로 Z를 식별하고,
  Z-to-future legal choice의 closed E/D/H certificate를 prequential loss로 승격한다.

고유 예측:
  미관측 stem/음절에서도 TRUE는 같은 C rule을 즉시 재사용하므로 같은 예산의
  SHUFFLE/TOKEN보다 pair reconstruction과 nonlocal future loss가 함께 좋다.

가장 싼 반증:
  train-only 1M에서 C를 써도 stable pair가 안 생기거나, pair가 생겨도 nonlocal
  legal choice에 5% 이상 도달하지 않거나, TOKEN이 같은 loss/bytes를 내면 즉시 종료한다.
```

## 식별 핵심

관측은 `(C,S,Y)`, 잠재 기능은 `Z`다.

```text
S = f(Z,C)
P(Y | S=f(z,c), C=c) = P(Y | Z=z)
```

각 C에서 f가 일대일이고, 같은 Z가 두 C에 나타나며, 서로 다른 Z의 future distribution이
다르면 `(f(z,0),f(z,1))`는 전역 Z 이름 permutation을 제외하고 식별된다. Z에 사람이
subject/object 이름을 붙일 필요가 없다.

Korean-PUD에서 Case 값이 있는 token은 3,187개, 전체 19%이며 Nom+Acc만 합쳐도 페이지의
POS별 수치 합은 2,531개, 약 15%다. 이 수치는 usable proof mass가 아니라 현상이 5%보다
작은 희귀 seed가 아니라는 외부 구조증거다.

- https://universaldependencies.org/treebanks/ko_pud/ko_pud-feat-Case.html

한국어 실시간 처리 연구에서도 원어민이 case marking을 이용해 뒤 구조를 anticipatory하게
예측한다. 이는 BPC 크기 증명이 아니지만 Z에 비국소 predictive information이 있다는 독립
증거다.

- https://pmc.ncbi.nlm.nih.gov/articles/PMC9496816/

## 여섯 메커니즘

### State

```text
Theta = {closed certificate u_p=(E_p,D_p,H_p,w_p)}
A_t   = current raw-boundary-local exact occurrence/proof ledger
g_t   = GLIM-C legal grammar state
```

Theta는 공유 rule bank, A_t는 주소-내용을 잃지 않는 작업기억이다. corpus row와 parameter를
섞어 세지 않는다.

### Write(address,value)

GLIM-C occurrence 주소에 `C`, surface suffix candidate `S`, future-independent raw boundary를
기록한다. AIA pairing이 통과한 뒤 `Role_Z(stem_occurrence,time)`를 쓰되 governor/event row는
쓰지 않는다.

### Compose

고정 Theta에서

```text
Compose(A,B)=LFP_Theta(A union Shift(B) union RawBoundary(A,B))
```

time-directed monotone proof와 exact deduplication을 사용한다. 학습 중 Theta 변경은 Compose
밖이다. node renaming을 제외한 결합법칙을 검사한다.

### Read(query,state)

현재 GLIM-C가 만든 legal branch query `NextChoice(q,b)`에 도달한 proof만 읽는다. 어느 술어가
governor인지 미리 정하지 않는다.

### Credit

```text
J = prequential legal-choice NLL
  + lambda_rec * E/D reconstruction error
  + lambda_mdl * rule description bits
  + lambda_work * indexed ledger bits
```

후보는 `E+D+H+w` 묶음으로만 승격/삭제한다. Cycle85의 support/NLL optimistic bound로
통과 불가능한 descendant를 sound하게 제거한다.

### LegalOutput

GLIM-C `Legal(g_t)`의 branch만 score하고 강제전이는 확률 1, illegal branch는 0이다. 모든
합법 문자 확률합 오차 `<=1e-10`을 요구한다.

## 비동형 상태 불변량

> `AIA-RAPI state는 GLIM 종성 intervention 아래 surface가 달라도 같은 미래법칙을 갖는
> 잠재기호를 raw inverse proof로 식별하고, 그 기호의 occurrence 주소에서 미래 legal query까지
> 닫힌 인과증명만 공유 rule로 보존한다.`

이는 다음과 다르다.

- exact suffix ledger: surface row를 그대로 저장하며 variant identity를 넘지 못함
- Cycle74 morphology role address: allomorph/역할을 이미 알고 governor를 먼저 선택
- role stack/GAST: 단일 attachment/parse state를 먼저 만듦
- RCR/FCA/context quotient: 주어진 edge/signature를 refinement하며 edge type을 만들지 못함
- causal-state quotient: whole history를 next distribution으로 합치며 address/value/query가 없음
- vector semantics: raw proof를 dense geometry에 소실

generic 부분은 Datalog, MDL, count table, branch-and-bound다. GLIM 고유분은 C proper-part가
pairing과 unseen-stem inverse decoder에 실제로 필요한지의 TRUE control 차이뿐이다.

## 합성·구별 반례

```text
합성:
  fixed Theta에서 Saturate(Saturate(A+B)+C)
  = Saturate(A+Saturate(B+C))
  exact equality를 요구한다.

구별:
  같은 surface stem sequence라도 latent Z 또는 occurrence order가 다른 A,B에서
  P(next|A) != P(next|B)인 등록 site를 하나 이상 요구한다.

절제:
  coda flip, learned pair swap, raw leaf removal, occurrence-address permutation,
  query removal 중 해당 proof와 gain이 사라져야 한다.
```

## 근본·형식·공학 카드

```text
근본 구조:
  GLIM의 종성 proper-part, prefix-free legal choice, forced transition, raw boundary가
  실제 E/D/H proof leaf다. 글자 모양 유사성을 의미로 가정하지 않는다.

형식 계약:
  AIA 식별은 Z 이름 permutation까지만 허용하고, E/D left-inverse, fixed-Theta Compose,
  occurrence identity, argument necessity, legal mass 1을 보존한다.

공학 경로:
  작은 discrete rule/count bank + sentence-local indexed bit ledger. dense embedding/head를
  쓰지 않아 parameter 절감 가능성은 있지만 총 bytes·불규칙 join·실제 속도는 측정 전 미확인이다.

generic 부분:
  unsupervised morphology search, probabilistic logic, MDL, indexed working memory.

GLIM 고유분:
  coda field를 train에서 공급받지 않고 raw code proper-part로 계산해 unseen surface에도
  같은 pairing/inverse rule을 적용하는 부분. TRUE-SHUFFLE/TOKEN으로만 귀속한다.

미확인 주장:
  Transformer보다 강하다, 0.05 BPC를 넘는다, 총메모리/속도/전력이 작다,
  lexical content semantics 전체를 해결했다.
```

## 승인 뒤 단일 1M CPU smoke

승인되면 새 파일 하나만 구현하고 다음 한 명령만 실행한다. GPU는 사용하지 않는다.

```powershell
py -X utf8 GLIM4_P_AIA_RAPI_1M_LOCAL.py `
  --cache GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz `
  --train-chars 1000000 `
  --eval-chars 200000 `
  --max-suffix-chars 3 `
  --hard-time-limit-sec 7200 `
  --output glim4_p_aia_rapi_1m_results.json
```

예상: CPU `10~120분` hard cap, peak RAM 사전문턱 `<=16GiB`, GPU `0`. 실제 cache가 raw
suffix/boundary 복원을 지원하지 않으면 다른 자료로 우회하지 않고 `BLOCKED_INPUT_CONTRACT`로
끝낸다.

생성 산출물:

```text
GLIM4_P_AIA_RAPI_1M_LOCAL.py
glim4_p_aia_rapi_1m_results.json
GLIM4_P_AIA_RAPI_1M_VERDICT_2026-08-29.md
```

## matched arms

```text
TRUE:
  canonical C proper-part + raw suffix/future facts

SHUFFLE:
  음절별 C mapping을 train-only로 permutation; 길이·빈도·candidate 수 동일

TOKEN:
  whole-symbol identity만 제공; 동일 suffix search, rule/count/ledger budget

SURFACE:
  allomorph를 합치지 않고 각 surface suffix를 별도 symbol로 유지하는 generic ablation
```

split, legal sites, support, smoothing, candidate order, early-stop은 arm 공통으로 고정한다.

## 성공 문턱

다음을 **모두** 통과해야 10M 제안을 열 수 있다.

```text
integrity:
  external model/label/parser 0
  train/eval leak 0
  legal mass error <= 1e-10
  packed/scalar replay mismatch 0

mechanism:
  paired closed predicate >= 1
  heldout unseen-stem E/D reconstruction >= 0.99 on covered rows
  raw-leaf necessity >= 0.80
  registered composition equality exact

natural reach:
  nonlocal proof = at least one intervening completed eojeol
  nonlocal proof mass >= 0.05 of eval legal choice sites
  documents >= 2

quality:
  fixed local GLIM-C base 대비 overall >= +0.05 BPC
  TRUE - SHUFFLE >= +0.03 BPC
  TRUE - TOKEN   >= +0.03 BPC
  paired-document bootstrap 95% CI low > 0 for both ownership margins

engineering:
  elapsed <= 7200 sec
  peak RAM <= 16 GiB
  rule bytes, persistent index bytes, peak active ledger bytes separately reported
```

pair 이름이 `은/는` 등 사람 기대와 맞는지는 post-hoc 설명일 뿐 성공관문이 아니다.

## 즉시 중단 문턱

다음 하나면 해당 계열을 봉인하고 폭·거리·suffix 길이·threshold·seed를 바꾸지 않는다.

```text
stable paired predicate 0
nonlocal mass < 5%
overall gain < 0.05 BPC
TRUE ownership margin 중 하나 < 0.03 BPC 또는 CI가 0 포함
raw-leaf necessity < 80%
TOKEN/SURFACE가 같은 state를 더 짧게 구현
search/RAM/time 문턱 초과
외부 형태규칙·parser 없이는 구현 불가능
```

## 최종 판정

`READY_FOR_APPROVAL`.

이 판정은 성공 선언이 아니다. 과거 수백 번과 달라진 핵심은 raw GLIM proper-part가 처음으로
`관측 internal auxiliary -> 식별 가능한 latent symbol -> parser-free future query proof`의
완전한 인과사슬에 들어갔다는 점이다. 자연효과·TOKEN 소유권·효율은 모두 미확인이며, 새 명시
승인 전에는 코드와 실행을 시작하지 않는다.

