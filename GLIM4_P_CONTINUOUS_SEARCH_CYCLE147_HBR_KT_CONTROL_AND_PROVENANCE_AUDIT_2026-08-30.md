# GLIM4-P 연속탐색 Cycle 147 — HBR-KT control·provenance 감사

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-KT`  
판정: `LITERAL_MARGIN_REPAIRED__READY_LATER_WITHDRAWN_BY_CYCLE148`

## 적발한 대조군 허점

Cycle143의 relation evidence에는 block-pair KT뿐 아니라 block 내부 endpoint degree KT가 들어간다.
따라서 FORM의 총 edge 수와 literal alphabet만 같아서는 arm이 matched가 아니다. literal별 degree vector가
달라지면 canonical form-context 정렬이 전혀 없어도 `J`와 fitted partition이 달라질 수 있다.

가장 작은 반례는 literal 둘, edge 둘이다.

```text
KT_2(2,0) = 3/8
KT_2(1,1) = 1/8
```

총 edge는 둘로 같지만 endpoint sequence evidence가 3배 다르다. 기존 natural `character-to-codeword`
SHUFFLE과 unconstrained random TOKEN은 word corpus에서 literal별 사용량을 보존하지 않으므로, 이후
TRUE 우위를 canonical GLIM 관계 소유권으로 단정할 수 없었다.

## 교정된 matched control

모든 arm은 CONTEXT relation을 bit-for-bit 공유하고 FORM count matrix의 다음 margin을 exact 공유한다.

```text
d_W(w) = sum_l F[w,l]       # 모든 WORD row degree
d_L(l) = sum_w F[w,l]       # 모든 signed-literal column degree
N_F    = sum_w,l F[w,l]     # total multiplicity
```

natural 단계의 고정 정의는 다음이다.

```text
TRUE:
  canonical word-to-signed-GLIM-literal count matrix.

SHUFFLE:
  같은 d_W 안에서 TRUE의 whole WORD rows를 seed-fixed nonidentity permutation.
  row multiset, every d_W, every d_L, N_F를 exact 보존한다.
  changed WORD-row fraction과 그 WORD의 CONTEXT token mass가 각각 90% 미만이면
  `BLOCKED_WEAK_SHUFFLE_INTERVENTION`으로 fit 전에 끝낸다.

TOKEN:
  d_L(l)개씩 literal label을 넣은 길이 N_F stub array를 만들고 seed-fixed Fisher-Yates 한 번으로 섞은 뒤,
  고정 WORD 순서에서 각 d_W(w) 길이만큼 잘라 row를 만든다.
  모든 margin을 exact 보존하고 d_W>0인 최종 WORD row signature가 전부 unique여야 한다.
  unique 실패, permutation 재시도 필요, 또는 TRUE/SHUFFLE과 hash 동일이면 model fit 전에
  `BLOCKED_MATCHED_TOKEN_CONSTRUCTION`으로 끝낸다.
```

TOKEN은 valid GLIM codeword일 필요가 없다. FORM layer 안에서만 쓰는 whole-word identity null이고,
실제 입력 실행과 출력은 세 arm 모두 canonical GLIM-C다. control 생성은 fit 전에 끝내고 validation을 보지
않으며 seed, shuffle algorithm, rejection rule을 결과 뒤 바꾸지 않는다.

## pure-Python toy의 exact fixture

toy FORM은 `WORD=6`, `LITERAL=4`, 각 row degree `4`, 각 column degree `6`으로 고정한다.

```text
TRUE rows:
  (4,0,0,0) (0,4,0,0) (0,0,4,0) (0,0,0,4) (1,1,1,1) (1,1,1,1)

SHUFFLE row indices:
  (1,0,3,2,5,4)

TOKEN rows:
  (2,2,0,0) (0,0,2,2) (2,0,2,0)
  (0,2,0,2) (2,0,0,2) (0,2,2,0)
```

세 arm은 모든 row/column margin과 total multiplicity가 exact 같고, TOKEN rows는 unique다. toy 결과는
여전히 algebra와 intervention-path 검사일 뿐 natural ownership 증거가 아니다.

## ordered-event law 경계

Cycle143의 `M_R`은 observed edge의 **ordered event sequence** 하나에 대한 exchangeable KT mixture다.
unordered count-table 자체의 probability라고 주장하지 않는다. 따라서 multinomial coefficient를 빠뜨린
식이 아니라, 원래 corpus event order를 condition한 sequence code다. toy는 hierarchical sequential product와
gamma form의 동치를 별도로 검사한다.

## Compose와 runtime provenance 경계

`Compose` 입력은 GLIM-C가 whitespace를 확정한 뒤의 closed WORD-event chunk다. bit/token 중간 chunk는
HBR-P Compose의 domain이 아니며 GLIM-C finite grammar state가 순차 실행한다. 따라서 Cycle143의 무제한
`S(A++B)` 표기는 whitespace-aligned P-state에 한정한다.

또한 HBR-KT online Read는 raw FORM을 매 step 다시 읽지 않고 fitted `z_W`를 사용한다. raw GLIM FORM은
fit 때 shared partition을 바꾸는 구조 prior이고, GLIM-C는 runtime legal execution/output을 계속 맡는다.
따라서 현재 후보는 `모든 P-read가 raw bit를 직접 재실행한다`고 주장할 수 없다.

후보가 GLIM 목표 안에서 생존하는 조건은 다음뿐이다.

1. exact-marginal TRUE가 SHUFFLE과 TOKEN을 nonlocal legal-bit BPC에서 모두 이긴다.
2. FORM 제거가 shared partition과 Read를 실제로 바꾼다.
3. generic word-class predictor 이득과 GLIM-owned 차이를 분리한다.

이 조건을 못 넘으면 HBR-KT는 generic class LM에 GLIM을 전처리로 붙인 것뿐이며 즉시 닫는다. OOV
form-conditioned runtime Read와 Transformer 우위는 아직 미확인이다.

## 판정

대조군 margin 허점은 결과 전에 exact construction으로 교정됐다. 그러나 Cycle148의 token-simulation
감사가 더 상위 GOAL 관문을 깨뜨려 Cycle144 READY를 철회했다. natural 1M, CPU toy, Docker, GPU,
dependency, scalable fitter는 실행 대상이 아니다. code/run은 여전히 0회다.
