# GLIM4-P 연속탐색 Cycle 130 — HBR 실행 가능한 Read·의존성 재감사

작성일: 2026-08-30  
대상: `GLIM4-P/HBR`  
판정: `NEEDS_MECHANISM_COMPLETION__DO_NOT_INSTALL_YET`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
GPU = NOT_RUN
SYSTEM_INSTALL = NOT_RUN
HBR_HYPOTHESIS = SURVIVES_BUT_UNTESTED
```

## 정정 결론

Cycle 128의 핵심 가설은 살아 있다. 그러나 Cycle 129는 실행환경만 없었던 것이 아니라,
`Read(query,state)`의 온라인 query-node 추론과 계산복잡도를 완전히 잠그지 않았다. 따라서
`READY_FOR_APPROVAL`은 성능실험 기준으로 성급했다. Docker나 WSL을 먼저 설치하지 않는다.

## 공식 구현 가능성

공식 `graph-tool`에는 필요한 원시 연산이 실제로 있다.

- `minimize_nested_blockmodel_dl(..., base_state=LayeredBlockState)`는 nested layered SBM을 적합한다.
- `eweight`는 multiedge multiplicity를 보존한다.
- `pclabel`은 서로 다른 node type이 같은 block에 들어가는 것을 막고 그 제약의 description
  length까지 센다.
- `modify_edge_dS(u,v,+1)`는 후보 edge를 실제로 쓰지 않고 description-length 차이를 계산한다.
- 공식 missing-edge 예제도 posterior partition 표본마다 이 값을 모아 likelihood ratio를 만든다.

즉 `posterior missing-edge law` 자체는 공학적으로 허구가 아니다.

공식 Windows native 설치 안내는 WSL을 요구한다. 공식 Docker image는 Windows에서도 실행 가능한
OS-agnostic 경로지만, 현재 PC에는 Docker, pixi, conda, mamba가 없고 실행 가능한 세 Python에도
`graph_tool`이 없다.

## frozen 700K 실제 graph 규모

`GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz`의 train 앞 700K를 Cycle 129의 공백 닫힘과
64-word segment 규칙으로 읽기 전용 계수했다.

| 항목 | 실측 |
|---|---:|
| cache positions / reconstructed text chars | 700,000 / 700,012 |
| closed word tokens | 167,710 |
| exact word types | 53,590 |
| context segments | 2,621 |
| CONTEXT multiplicity / condensed edges | 167,710 / 155,180 |
| FORM multiplicity / condensed edges | 11,658,928 / 4,189,916 |
| total nodes estimate | 56,322 |
| total condensed edges estimate | 4,345,096 |
| validation closed word tokens | 48,407 |

cache의 `<unk>` 한 position이 문자열 5자로 복원되므로 cache position과 Python 문자열 index를
혼용하면 split이 달라진다. Cycle 131은 cache index `0:700000`, `700000:1000000`을 먼저 자른 뒤
각 조각을 복원한다고 고정해야 한다.

FORM은 CONTEXT보다 multiplicity `69.52x`, condensed edge `27.00x` 크다. independent layered
model이 층을 분리하더라도 fit time·RAM과 joint partition objective의 실제 위험이다.

## Cycle 129에 남아 있던 실행 불능점

### 1. 새 query segment의 block 추론이 없음

`d*`에 past-word edge를 붙인다고만 했고, 학습 graph에 없던 `d*`를 어느 segment block에
배정하거나 어떤 posterior로 평균할지 정하지 않았다. 이 값이 바로 모든 후보 word 확률을
바꾸므로 구현 세부가 아니라 Read 법칙의 일부다.

### 2. MAP와 posterior average가 섞여 있음

MDL 최저 partition 한 개를 쓸지, MCMC posterior 표본을 평균할지, 평균한다면 burn-in·표본 수·
간격을 정하지 않았다. seed 하나만으로는 stopping rule이 고정되지 않는다.

### 3. node-type constraint가 없음

WORD, SEGMENT, signed literal을 같은 unconstrained block space에 둘지, `pclabel`로 분리할지
정하지 않았다. text bipartite/multilayer model에서 이는 model class 자체를 바꾼다.

### 4. 후보 word 전수 link score가 시간계약과 충돌

검증 word position마다 53,589개 known word를 직접 `modify_edge_dS`로 점수화하면 arm 하나,
branch 하나만 `2,594,131,130`회다. TRUE/SHUFFLE/TOKEN과 full-prefix/last-4를 합치면
`15,564,786,780`회다. block·degree sufficient class로 정확히 묶는 식이나 batch API 검증 없이
7,200초 계약은 성립하지 않는다.

### 5. compression comparator의 coded bits가 없음

explicit CONTEXT edge list의 segment ID와 word ID를 몇 bit로 부호화하는지, relation state에
degree sequence·hierarchy·block count를 어디까지 포함하는지 정하지 않았다. 이 상태에서는
compression gate가 사후 선택 가능하다.

## 성공·실패 원리에 따른 판정

```text
맞음:
  HBR은 unseen edge distribution을 정의하는 비장부 generative law를 가진다.
  raw GLIM FORM이 partition에 인과적으로 들어가며 TRUE/SHUFFLE/TOKEN 귀속이 가능하다.

틀림:
  graph_tool만 설치하면 Cycle 129를 그대로 실행할 수 있다.
  4.35M-edge fit 성공만으로 48K causal reads가 2시간 안에 끝난다.

미확인:
  FORM이 context block을 유용하게 바꾼다.
  exact score-equivalence batching이 존재하고 전체 read가 7,200초 안에 끝난다.
```

## 다음에 채워야 할 비동형 조건

새 실험이나 dependency 설치 전에 다음 다섯 항목을 하나의 식으로 고정해야 한다.

1. `pclabel={WORD,SEGMENT,LITERAL}`, FORM/CONTEXT independent layers, eweight multiedge의 정확한
   model class.
2. prefix query vertex의 bottom-block posterior 또는 MAP 배정식과 tie-break.
3. `q(w|prefix)`를 block·context-degree sufficient class로 묶어도
   `modify_edge_dS`와 동일하다는 synthetic equality gate.
4. posterior 표본 수를 없앤 MDL-point law 또는 고정 posterior schedule 중 하나.
5. explicit ledger와 relation state의 exact bit-accounting 식.
6. `<unk>` 확장에 흔들리지 않는 cache-index split과 한 sentinel node 처리.

이 다섯 항목을 채운 Cycle 131만 다시 `READY_FOR_APPROVAL`을 받을 수 있다. 그전에는 Docker,
WSL, dependency 설치, 코드, CPU 1M, GPU를 실행하지 않는다.

## 공식 근거

- graph-tool install: https://graph-tool.skewed.de/installation.html
- layered nested SBM: https://graph-tool.skewed.de/static/docs/stable/demos/inference/inference.html#layered-networks
- `LayeredBlockState`: https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.inference.LayeredBlockState.html
- missing-edge posterior scoring: https://graph-tool.skewed.de/static/docs/stable/demos/reconstruction_direct/reconstruction.html#edge-prediction-as-binary-classification
- official Docker image: https://hub.docker.com/r/tiagopeixoto/graph-tool/tags
