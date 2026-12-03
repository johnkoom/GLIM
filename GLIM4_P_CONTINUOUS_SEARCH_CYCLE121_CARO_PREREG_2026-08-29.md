# GLIM4-P 연속탐색 Cycle 121 — CARO 단일후보 사전등록

작성일: 2026-08-29  
후보명: `GLIM4-P/CARO` — Canonical Allomorphic Role Operator  
판정: `READY_FOR_APPROVAL`

```text
CODE = NOT_CREATED
TRAINING = NOT_RUN
GPU = NOT_RUN
USER_FRESH_APPROVAL = REQUIRED
```

## 사용자 지시 잠금

```text
목표:
  GLIM 문자-비트와 합법 조립을 소실하지 않으면서 raw 말뭉치의 동적 의미·문맥 관계를
  학습·보존·선택 읽는 GLIM 고유 일반 예측 알고리즘 후보를 만든다.

반드시 지킬 것:
  과거 실패 반복 금지, vector/pretrained/embedding/teacher 금지,
  State/Write/Compose/Read/Credit/LegalOutput과 TRUE/SHUFFLE/TOKEN 감사.

하면 안 되는 것:
  은/는·이/가·을/를·-(으)면서 같은 문자열, 역할명, 형태소 경계, parser, gold SRL을 공급한다.
  작은 local suffix 복원을 일반 의미 성공으로 확대한다.

이번에 허가된 범위:
  이론감사와 사전등록까지. 코드·CPU oracle·학습·GPU는 아직 미승인이다.
```

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  GLIM의 문자-비트 직접 치환과 합법 실행·조립 구조가 일반 벡터 임베딩의 전처리 장식으로
  소실되지 않으면서, 말뭉치의 동적 의미·문맥 관계를 학습·보존·선택 읽기하는 GLIM 고유
  일반 예측 알고리즘 후보를 도출한다.

현재 미해결 병목:
  raw suffix에서 태어난 관계표지가 앞절의 정확한 내용을 현재 legal query로 보내는 연산.

직접 메커니즘:
  GLIM 종성조건 이형태로 latent role·connector를 자생시킨다. connector마다 exact role map에
  작용하는 partial carry/clear 함수를 next-loss로 배우고, 현재 절 role topology가 carry된
  raw GLIM 값 하나를 직접 주소로 읽는다.

직접 측정값:
  allomorph reconstruction, nonlocal proof mass, content swap/clear 손실,
  overall BPC, TRUE-SHUFFLE-TOKEN, ledger bytes, latency/RAM.

성공 시 달라지는 것:
  PCBR의 자연판에 없던 query와 의미있는 상태전이가 생기고, AIA의 Z-only broadcast가
  exact address-value relation carry로 바뀐다.

범위 이탈 방지:
  응용·분류·외부 annotation이 아니라 같은 raw next-choice loss만 심판한다.
```

## 성공원리에서 새 불변량까지

```text
검증된 원리 A:
  PCBR 합성판은 postfix가 주소를 주면 분리 cell의 exact write/read, pair swap,
  direct query가 100% 작동했다.

원인 A:
  주소와 내용을 anonymous state에 섞지 않고 exact cell로 보존했다.

검증된 원리 B:
  AIA 1M은 raw 종성 proper-part만으로 를/을, 는/은, 가/이 세 pair를 상위에서 찾고
  unseen-stem reconstruction 1.0을 냈다.

원인 B:
  surface identity가 아니라 coda intervention과 future-law invariance가 latent role을 만들었다.

기존에 없던 능력:
  자연 connector가 어느 role value를 다음 절에 유지하고 현재 query가 무엇을 읽을지 결정하기.

새 메커니즘:
  coda-certified connector Zc가 exact latent-role map F에 partial operator T_Zc를 실행한다.

고유 예측:
  TRUE는 unseen stem에서도 같은 role·connector operator를 재사용해 CONTENT_SWAP/CLEAR에
  민감한 nonlocal BPC를 내고, 같은 row·cell 예산의 SHUFFLE/TOKEN보다 좋아야 한다.

가장 싼 반증:
  1M raw CPU oracle에서 valid role-carry certificate가 0이거나, content를 지워도 손실이
  변하지 않거나, ownership margin이 0.03 BPC 미만이면 즉시 종료한다.
```

## 자연 구조증거

기존 frozen 1M AIA 산출물은 세 case-like pair에 각각 최소 variant support
`6,382 / 7,306 / 5,622`, unseen-stem reconstruction `1.0`을 기록했다. 이는 role 이름을
공급하지 않아도 raw coda intervention으로 반복 가능한 role seed가 생긴다는 직접 내부 증거다.

한국어 연결어미는 predicate에 붙어 절을 연결한다. 독립 연구는 `-myense`가 두 절의 동일주체를
강하게 요구하며 한 담화연구에서 coreferential subject가 `86%`였다고 정리한다.

- https://escholarship.org/content/qt58z7r4dg/qt58z7r4dg_noSplash_bdce0507fe3f5e4204bc06692a487b69.pdf
- https://pmc.ncbi.nlm.nih.gov/articles/PMC7078364/

`-(으)면서`는 종성 유무에 따른 two-form ending이고 clause relation과 subject carry를 함께
가진다. 이 문자열을 코드에 넣지 않고, raw에서 같은 단일-symbol 삽입 law가 여러 suffix root에
반복될 때만 발견한다.

이 증거는 `>=0.05 BPC`를 보장하지 않는다. 다만 natural role address와 connector-driven
carry가 동시에 존재한다는 코드 전 양성으로는 충분하다.

## raw operator birth

공백으로 닫힌 어절의 suffix 길이 `1..3`을 전부 후보로 둔다.

```text
C  : suffix 직전 음절의 canonical GLIM 종성 proper-part
S  : 관측 surface suffix
e  : 둘 이상의 서로 다른 suffix root에서 반복되는 한 GLIM-symbol prefix insertion
Zr : latent nominal-role marker
Zc : latent clause-connector marker
Y  : suffix 이후 legal choice/boundary trace
```

후보 pair는 다음 묶음으로만 승격한다.

```text
S1 = e ++ S0
S = f(Z,C)
P(Y | f(Z,0), C=0) approximately P(Y | f(Z,1), C=1)
heldout decoder: (Z,C) -> S
raw coda leaf 또는 e를 제거하면 reconstruction/next-loss가 악화
```

`e`, suffix, 역할·connector 이름은 사전 공급하지 않는다. `Zr`은 같은 절 안의 content span을
주소화할 때, `Zc`는 predicate-final span을 닫고 다음 절 방향의 carry certificate가 있을 때만
그 기능으로 승격한다. 나머지는 `OTHER`로 남는다.

## State

```text
Theta:
  closed allomorph certificates와 connector별 partial role operator T_Zc

F_t:
  현재 열린 절의 exact partial map {Zr -> (raw GLIM span, occurrence address)}

K_t:
  직전 connector operator가 다음 절로 carry한 exact role cells

D:
  (Zc, Zr, raw value, query proof) -> legal branch integer counts

g_t:
  GLIM-C legal grammar state
```

`F_t`, `K_t`, `D`의 물리 bit를 전부 센다. CARO의 새 부분은 `D` 자체가 아니라 self-grounded
operator가 exact role map을 변환해 현재 query의 직접 주소를 만든다는 점이다.

## Write(address,value)

1. role certificate가 닫히면 suffix 앞의 exact raw span을 `F_t[Zr]`에 쓴다.
2. connector certificate가 닫히면 같은 raw 절의 마지막 predicate span과 `F_t`를 event로 닫는다.
3. `K_(t+1) = T_Zc(F_t)`를 실행한다. 각 role cell은 `CARRY` 또는 `CLEAR`이며 역할명은 없다.
4. 새 절에서 같은 `Zr`이 다시 쓰이면 그 cell만 새 occurrence로 대체한다.

첫 오른쪽 술어, 빈도 purity, gold role, morphology parser를 쓰지 않는다. connector occurrence가
독립 clause boundary이므로 Cycle118A/119/120의 governor-first 순서를 사용하지 않는다.

## Compose

고정 `Theta`에서 connector operator는 partial-map endomorphism이다.

```text
T_(z2,z1) = T_z2 o T_z1
```

함수합성은 결합적이다. raw segment state는 occurrence address shift, boundary fact union,
connector closure를 적용한다.

```text
Compose(S_A,S_B)
  = Close_Theta(S_A union Shift(S_B) union RawBoundary(A,B))
```

미완 절과 미완 suffix 후보를 boundary state에 포함하고 exact count union을 쓰면
`S(A++B)=Compose(S(A),S(B))`를 node renaming 이외 exact equality로 검사할 수 있다.

## Read(query,state)

현재 legal site가 만든 query는 다음뿐이다.

```text
q_t = (g_t, active Zc, observed current-clause role topology, raw local proof)
```

q가 요구하는 latent role `Zr`이 현재 `F_t`에 없고 `K_t`에 있으면 그 exact carried cell 하나를
읽는다. 모든 cell broadcast, nearest-neighbor scan, dense similarity는 없다.

```text
row = D[Zc, Zr, K_t[Zr], q_t]
P(b|state) proportional to base_GLIM(g_t,b) + count_residual(row,b)
```

등록되지 않은 exact value/query는 role-only 또는 base GLIM으로 backoff하며 의미 유사성을
가장하지 않는다.

## Credit

학습단위는 다음 전체 묶음이다.

```text
u = (allomorph E/D, role write, connector close, T_Zc carry edge,
     query reachability, legal branch counts)

J = prequential legal-choice NLL
  + lambda_rec * allomorph reconstruction
  + lambda_mdl * rule bits
  + lambda_mem * (persistent D bits + peak F/K bits)
```

다음 intervention을 개별로 통과해야 한다.

```text
CODA_REMOVE, INSERTION_REMOVE, CONNECTOR_SWAP,
ROLE_VALUE_SWAP, CONTENT_CLEAR, Z_ONLY_BROADCAST
```

carry edge 하나를 제거·교환했을 때 그 edge를 지난 nonlocal legal sites의 loss가 악화돼야 한다.
suffix 복원 이득이나 base-code 절대차를 CARO credit으로 세지 않는다.

## LegalOutput

GLIM-C의 `Legal(g_t)` branch만 score한다. forced transition은 확률 `1`, illegal branch는 `0`이고
각 legal choice node에서 integer-count residual과 base logit을 한 번 정규화한다. 전체 합법
문자 확률합 오차는 `<=1e-10`이어야 한다.

## 비동형 상태 불변량

> `CARO state는 raw coda intervention으로 자생한 clause connector가 exact latent-role map에
> partial carry/clear 함수를 실행하고, 현재 절의 role topology가 그 결과의 한 raw GLIM cell을
> 직접 주소로 읽는 상태다.`

## 과거 실패사 대조

| 계열 | 실패 원인 | CARO의 직접 변화 |
|---|---|---|
| PCBR natural word-start | postfix가 semantic address가 아니고 query 없이 네 cell broadcast | coda-invariant role·connector certificate와 current-role direct query |
| GAST | 임의 jong/phase를 PUSH/POP으로 오인 | 자연 connector의 실측 carry law만 operator로 승격 |
| GLIM3 118A/119/120 | first-right predicate·topic carry·role purity가 clause governance 실패 | connector가 predicate-final 절을 먼저 닫고 latent-role map 전체에 작용 |
| AIA-RAPI 1M | pair-id set만 sentence-wide feature로 사용 | exact role value cell, connector transform, query-selective row |
| exact event ledger | 주소가 gold/suffix table이고 relation law 없음 | ledger는 backend일 뿐, 주소·scope·carry가 raw closed certificate에서 공동 생성 |

CARO는 PCBR register 수·LR 조정도, AIA suffix subset 조정도 아니다. 세 계열에서 각각 검증된
`exact separated cell`, `raw allomorph address`, `connector scope`를 한 partial-map 상태전이로
닫는다.

## 합성·구별 반례

```text
두 이력:
  A와 B가 같은 connector를 가지되 같은 Zr cell의 raw value가 x != y.

필수:
  CARO(A)[Zr]=x != CARO(B)[Zr]=y
  등록 query q에서 P(next|A) != P(next|B)

ROLE_VALUE_SWAP:
  x,y를 교환하면 해당 role-addressed prediction만 교환되고 다른 cell은 불변.

CONNECTOR_SWAP:
  Zc를 교환하면 T_Zc가 지정한 carry/clear 결과만 변함.

COMPOSE:
  세 조각의 좌·우 결합에서 emitted event, open frame, carried map, counts exact equality.
```

## 근본·형식·공학 카드

```text
근본 구조:
  GLIM 종성 proper-part가 role과 connector surface pair의 unseen-stem inverse proof에 실제 쓰이고,
  prefix-free legal execution이 모든 occurrence와 output provenance를 보존한다.

형식 계약:
  E/D left-inverse, exact role map, partial-function composition, pair-swap distinction,
  fixed-Theta associativity, legal probability mass 1.

공학 경로:
  dense vector/attention 없이 작은 operator bank와 direct integer-key read가 가능하다.
  대신 D는 corpus와 함께 커질 수 있으며 total bytes, irregular hash latency, cache miss를 실측한다.

generic 부분:
  partial maps, exact registers, count ledger, MDL, Datalog-style closure.

GLIM 고유분:
  coda-conditioned pair discovery와 unseen-stem role/connector execution이 CARO nonlocal gain에
  기여한 몫만 TRUE-SHUFFLE/TOKEN으로 인정한다.

미확인 주장:
  0.05 BPC 통과, Transformer 우위, 작은 총메모리, GPU 효율, 일반 lexical semantics 완성.
```

## 승인 뒤 단일 1M CPU oracle

승인되면 새 코드 한 파일만 만들고 다음 명령 하나만 실행한다. GPU는 사용하지 않는다.

```powershell
py -X utf8 GLIM4_P_CARO_1M_LOCAL.py `
  --cache GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz `
  --train-chars 1000000 `
  --eval-chars 200000 `
  --max-suffix-chars 3 `
  --minimum-support 32 `
  --hard-time-limit-sec 7200 `
  --output glim4_p_caro_1m_results.json
```

고정 split은 train 앞 `400,000` discovery, 뒤 `600,000` rule/count fit, untouched val 앞
`200,000` final evaluation이다. 한 symbol prefix insertion은 둘 이상의 suffix root에서 반복돼야
한다. top-K suffix, 한국어 문자열 allowlist, 결과 뒤 threshold 변경은 없다.

예상 상한은 CPU `<=120분`, peak RAM `<=16 GiB`, GPU `0`이다. hard cap이나 입력계약을 넘으면
우회하지 않고 종료한다.

## matched arms

```text
TRUE:
  canonical coda proper-part + raw suffix/span/value

SHUFFLE:
  음절별 coda mapping을 discovery 이전 train-only permutation;
  codeword multiset·길이·빈도·suffix search·row/cell 예산 동일

TOKEN:
  whole-symbol identity만 제공;
  동일 insertion search, operator 후보수, count/ledger byte budget

Z_ONLY:
  발견한 role/connector type은 쓰되 exact role value와 carry cell을 제거

CLEAR:
  connector에서 모든 role cell clear
```

## 성공 문턱

다음을 전부 통과해야 후속 10M 제안을 열 수 있다.

```text
integrity:
  external label/parser/model 0
  split leak 0
  packed/scalar mismatch 0
  legal mass error <= 1e-10

mechanism:
  closed role certificate >= 1
  closed connector carry certificate >= 1
  heldout covered allomorph reconstruction >= 0.99
  raw-leaf necessity >= 0.80
  ROLE_VALUE_SWAP/CONNECTOR_SWAP causal exactness >= 0.95
  registered Compose equality exact

natural reach:
  source와 target 사이 completed eojeol >= 1
  nonlocal proof mass >= 0.05 of all eval legal choice sites
  proof documents >= 2

quality:
  fixed local GLIM-C base 대비 overall >= +0.05 BPC
  TRUE - SHUFFLE >= +0.03 BPC
  TRUE - TOKEN   >= +0.03 BPC
  TRUE - Z_ONLY  >= +0.03 BPC
  TRUE - CLEAR   >= +0.03 BPC
  CONTENT_CLEAR/ROLE_VALUE_SWAP 각각 악화 >= +0.03 BPC
  paired-document bootstrap 95% CI low > 0 for ownership margins

engineering:
  elapsed <= 7200 sec
  peak RAM <= 16 GiB
  rule bytes, persistent D bytes, peak F/K bytes, p50/p95 query latency 별도 보고
```

## 즉시 중단 문턱

다음 하나면 CARO 자연계열을 봉인하고 suffix 폭, support, operator 수, carry mask, row budget,
seed를 바꿔 재시험하지 않는다.

```text
valid role 또는 connector-carry certificate 0
nonlocal mass < 5%
overall gain < 0.05 BPC
ownership/value-ablation margin 하나라도 < 0.03 BPC 또는 CI가 0 포함
raw-leaf necessity < 80%
TOKEN/Z_ONLY/CLEAR가 같은 예측을 더 짧게 구현
search/RAM/time/input 계약 초과
외부 형태규칙·parser 없이는 operator birth 불가능
```

## 산출물

```text
GLIM4_P_CARO_1M_LOCAL.py
glim4_p_caro_1m_results.json
GLIM4_P_CARO_1M_VERDICT_2026-08-29.md
```

## 최종 판정

`READY_FOR_APPROVAL`.

이 판정은 자연 성능 성공이 아니다. Cycle119의 connector scope seed가 단순 label에서 끝나지 않고,
PCBR의 exact separated memory와 결합해 `raw role address -> clause close -> role-value transform ->
current direct query`의 완전한 인과사슬을 처음 만든다는 뜻이다. 코드·CPU oracle·학습은 사용자의
새 명시승인 전에는 시작하지 않는다.

