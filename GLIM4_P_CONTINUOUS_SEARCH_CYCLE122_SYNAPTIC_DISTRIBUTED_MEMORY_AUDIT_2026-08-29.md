# GLIM4-P 연속탐색 Cycle 122 — 시냅스식 분산기억 감사

작성일: 2026-08-29  
판정: `NO_NEW_HYPOTHESIS__MEMORY_LIFETIME_BINDING_AND_CONTROL_REMAIN_SEPARATE`

```text
CODE = NOT_CREATED
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL

raw GLIM 문자-비트와 합법 실행을 전처리 장식으로 소실하지 않으면서 동적 의미·문맥 관계를
학습·보존·선택 읽는 GLIM 고유 일반 예측기관을 찾는다. 과거 Hebbian/SNN/fast-weight/Boolean
clause/외부 parser 계열은 이름만 바꿔 다시 열지 않는다.

## 기존 판정 기준 재확인과 중복 정정

`수학적으로 vector인가`는 유효한 금지선이 아니다. 유한한 뉴런 활성, 비트열, automaton state,
register도 좌표를 붙이면 전부 vector로 표현할 수 있다.

유효한 금지선은 다음이다.

```text
금지:
  raw GLIM bit가 입력 직후 익명 learned embedding으로 바뀌고 이후 인과경로에서 사라짐

허용 가능:
  GLIM legal choice bit가 끝까지 이름·위치·provenance를 가진 고정 wire/cell로 남고,
  State/Write/Read/LegalOutput의 실제 분기조건으로 직접 사용됨

소유권 판정:
  TRUE wire를 SHUFFLE/TOKEN으로 바꾸면 같은 예산에서 nonlocal loss가 유의하게 악화돼야 함
```

따라서 sparse binary neural activity도 수학적으로는 vector지만, raw GLIM wire가 끝까지
load-bearing이면 dense embedding 전처리와 동일하다고 자동 판정하지 않는다.

이 기준은 Cycle122의 새 발견이 아니다. `Cycle5 — 무벡터 기준 교정`이 이미 같은 이유와
운용기준을 확정했다. GLIM3-684 BMMA 감사도 `매 시점·매 층 C/J/T 원시 비트가 상태 전이
게이트에 직접 작용`하는 계약을 제시했고, GLIM3-701 TAPES가 실제로 이를 시험했다.

```text
TAPES TRUE BPC       4.88402748
TOKEN BPC            4.87867498  -> TRUE보다 좋음
SHUFFLE BPC          4.88220739  -> TRUE보다 좋음
TOKEN-TRUE paired CI [-0.008306, -0.002400]
```

따라서 named causal wire는 필요한 판정조건이지만 새 메커니즘도 충분조건도 아니다.
Cycle122의 새 기여는 active dendrite·complex synapse·Assembly Calculus 세 묶음의 환원뿐이다.

## 문헌에서 추출한 세 후보

### 1. active-dendrite context cells

같은 feedforward pattern을 문맥별 다른 cell로 표현하고, distal dendritic segment가 과거의
sparse coincidence를 감지해 local winner를 고른다. 단순 pairwise Hebbian field와 달리
`현재 GLIM choice column x 과거 context conjunction`을 분리할 수 있다.

근거:

- https://www.frontiersin.org/journals/neural-circuits/articles/10.3389/fncir.2016.00023/full

### 2. complex metaplastic synapse

빠른 변수에 새 기억을 쓰고 양방향 결합된 느린 변수로 전달하면 overwriting을 늦춰 memory
lifetime을 synapse 수에 거의 선형으로 늘릴 수 있다.

근거:

- https://www.gatsby.ucl.ac.uk/~pel/tnlectures/papers/benna_fusi.pdf
- https://pmc.ncbi.nlm.nih.gov/articles/PMC2525933/

### 3. Assembly Calculus

희소 뉴런 assembly를 project, associate, merge하고 Hebbian synapse로 결과를 보존한다. 고수준
조립연산을 뉴런·시냅스 동역학으로 내릴 수 있다.

근거:

- https://pmc.ncbi.nlm.nih.gov/articles/PMC7322080/
- https://arxiv.org/abs/2108.02189

## 여섯 메커니즘 환원

| 후보 | State | Write | Compose | Read | Credit | LegalOutput |
|---|---|---|---|---|---|---|
| active dendrite | context cell + segment synapse/permanence | local segment plasticity | 독립 block exact compose 없음 | current column 안 predicted cell 선택 | Hebbian 또는 eligibility x signal | GLIM-C로 붙일 수 있음 |
| complex synapse | synapse마다 여러 시간척도 변수 | fast-to-slow diffusion | 같은 synaptic dynamics의 순차 적용뿐 | 별도 smart selector가 필요 | modification trace 보존 | 없음, GLIM-C로 붙여야 함 |
| assembly | sparse cell set + connectivity graph | Hebbian projection/merge | supplied project/merge command | assembly firing/readout | local cofire | parser control과 GLIM-C를 외부 공급 |

## 실패계보 환원

### active dendrite

context-specific binding은 단순 Flow-Hebbian보다 강하다. 그러나 segment는 결국 temporally typed
input conjunction을 저장한 sparse Boolean clause다. segment를 고정하면 bounded Boolean/Tsetlin
계열, 계속 만들면 context 수에 따라 커지는 synaptic clause ledger다. 독립 block의 compact exact
Compose도 없다. Cycle111의 `Boolean clause / structural-plasticity` 경계를 벗어나지 못한다.

### complex synapse

새 정보의 주소·내용·질문을 만들지 않고 이미 발생한 synaptic modification의 수명만 늘린다.
원 논문도 preprocessed, uncorrelated modification pattern과 ideal-observer readout을 기준으로 한다.
GLIM의 성공원리 중 `여러 시간척도`는 강화하지만 `separated binding/selective query`는 만들지
않는다. 따라서 새 알고리즘이 아니라 기존 synaptic matrix의 보존장치다.

### Assembly Calculus

merge/bind는 실제 조립연산이지만 lexical assembly, brain area, inhibit/disinhibit command,
word-specific syntactic action과 readout topology가 공급된다. parser 실험도 100-word lexicon과
hand-designed 10 syntactic patterns을 사용한다. raw GLIM next-loss가 predicate·command·query를
자기발생시키는 증거가 아니다. sparse assembly 자체도 characteristic vector이고 연결 graph가
내용에 따라 자란다.

### 셋을 결합해도 남는 구멍

```text
active dendrite = context conjunction/binding
complex synapse = long retention
assembly       = supplied merge/control
```

세 기능을 붙이면 `잘 보존되는 sparse Boolean assembly machine`은 된다. 그러나 raw 말뭉치에서
어떤 assembly가 address인지, 어느 merge가 현재 query인지, 어떤 content transform을 실행할지는
여전히 외부 command 또는 clause/graph 성장으로 지불한다. 닫힌 실패 세 개의 병렬 결합은 새
State invariant가 아니다.

## 근본·형식·공학 카드

```text
근본:
  GLIM bit는 named legal-choice wire로 끝까지 남길 수 있다. 이것은 dense embedding과 다르다.

형식:
  distinct context를 low-error로 선택 읽으려면 synapse/segment/cell 상태가 그 정보량을 보존해야 한다.
  fixed population이면 collision/interference, growing population이면 distributed ledger 비용을 낸다.

공학:
  binary sparse activity와 local update는 dense attention보다 event-driven 구현 가능성이 있다.
  하지만 irregular synapse access, segment search, poor batching과 총 synapse byte를 반드시 센다.

언어학:
  GLIM legal boundary는 assembly control의 일부를 공급할 수 있지만 일반 semantic predicate와
  discourse query까지 공급하지 않는다.
```

## 비동형 후보가 되기 위한 정확한 추가조건

시냅스 계열은 아래 한 문장을 구성적으로 만족할 때만 다시 연다.

> GLIM legal-choice wire에서 자생한 재사용 가능한 segment law가 occurrence/context 수가 아니라
> relation-law complexity에 따라 증가하고, 독립 block summary가 compact하게 합성되며, 같은
> 법칙이 current legal query를 직접 선택하고 matched TRUE가 SHUFFLE/TOKEN보다 작다.

즉 필요한 것은 더 영리한 Hebbian update가 아니라 `GLIM-derived reusable relation law + compact
Compose + direct query`다.

## 판정

```text
맞음:
  시냅스 분산기억은 큰 explicit row table을 binary connectivity와 local state로 분산할 수 있다.
  active dendrite는 과거 단순 Flow-Hebbian보다 conjunction binding이 강하다.

틀림:
  분산했다는 이유로 장부 정보량이 사라진다.
  metaplasticity나 assembly merge가 raw semantic address/query를 자동 발명한다.

현재 판정:
  NO_NEW_HYPOTHESIS.
  이 문헌 묶음의 구현·SNN 튜닝·GPU는 열지 않는다.
```

## 내부 중복 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE5_NONVECTOR_CRITERION_2026-08-29.md`
- `GLIM3_684_BMMA_RUNTIME_PROBE_판정.md`
- `GLIM3_701_TAPES_판정.md`
