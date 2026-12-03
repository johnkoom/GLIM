# GLIM4-P 연속탐색 Cycle 135 — HBR-CL partition fitter 경로 감사

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
판정: `EXISTING_DOCKER_GRAPH_TOOL_IS_MINIMAL_FAITHFUL_ROUTE__GPU_SUBSTITUTION_REJECTED`

```text
CODE = NOT_WRITTEN
DOCKER_DESKTOP = NOT_STARTED
IMAGE_PULL = NOT_RUN
GRAPH_TOOL = NOT_RUN
NATURAL_DATA = NOT_READ
GPU = NOT_RUN
```

## 한 줄 결론

Docker는 HBR-CL의 수학적 구성요소가 아니다. 그러나 Cycle132가 고정한 typed/layered nested
degree-corrected microcanonical SBM을 그대로 fit하려면 `graph-tool` 또는 이에 동형인 fitter가 필요하다.
현재 Windows에서는 이미 설치된 Docker Desktop의 official graph-tool image가 가장 작은 변경이다.
GPU clustering이나 순수 Python 휴리스틱으로 대체하면 같은 후보가 아니다.

## 활성 GOAL 연결

```text
미해결 병목:
  raw GLIM FORM과 CONTEXT가 공유하는 typed/layered MDL partition Theta를 실제로 만들 수 있는가.

직접 메커니즘:
  WORD/SEGMENT/LITERAL type constraint, FORM/CONTEXT independent layers, multiplicity,
  degree correction, nested MDL을 동시에 보존한 point partition을 fit한다.

직접 측정:
  API 계약, type/layer 보존, same-seed reproducibility, description length,
  graph-tool edge delta 대 Cycle134 exact oracle 일치.

우회 방지:
  임의 community detection, embedding clustering, GPU GNN, modularity, k-means로 바꾸지 않는다.
```

## 공식 구현·수학 감사

확인된 사실은 다음과 같다.

1. `minimize_nested_blockmodel_dl`은 multilevel MCMC sweep의 wrapper이며 agglomerative nested MDL
   minimization을 수행한다. 공식 복잡도는 `O(E log^2 V)`이고 OpenMP 병렬 구현이다.
2. `LayeredBlockState(ec, independent=True)`는 FORM/CONTEXT 같은 독립 edge layer를 지원한다.
3. `BlockState`의 `pclabel`은 서로 다른 type label의 vertex가 같은 block에 들어가지 못하게 하면서
   partition description length에도 반영한다.
4. 공식 문서는 fitter가 확률적이며 실행마다 다른 partition을 낼 수 있다고 명시한다. 따라서 한 번의
   partition을 수학적 유일해로 과장하면 안 된다.
5. graph-tool은 Python-only package가 아니라 C++ library wrapper이며 Boost/CGAL 등 의존성이 있다.
   Windows 공식 경로는 WSL이고, official Docker image는 Windows에서도 쓸 수 있는 OS-agnostic 경로다.
6. 공식 fitter의 병렬 경로는 CPU/OpenMP다. GPU를 돌린다는 사실은 같은 objective·move law·MDL을
   보존하지 않으므로 대체 근거가 아니다.

Cycle131이 집계한 약 `V=56,322`, condensed `E=4,345,096`에서는 순수 Python으로 동일 multilevel
move/entropy bookkeeping을 새로 구현하는 것은 단순 dependency 제거가 아니라 새 fitter 발명이다.
결과가 달라져도 HBR 가설과 구현 오류를 분리할 수 없어 이 경로는 현재 기각한다.

## 경로 비교

| 경로 | Cycle132 계약 보존 | 시스템 변경 | 판정 |
|---|---|---|---|
| 기존 Docker + official graph-tool image | 예 | image pull/격리 실행 | 채택 |
| WSL에 graph-tool 설치 | 예 | apt repo/package 설치 | 더 큰 변경, 보류 |
| 순수 Python custom fitter | 미증명 | code 대규모 추가 | 기각 |
| GPU community/GNN clustering | 아니오 | 새 모델·목적함수 | 기각 |
| fixed/random partition | 아니오 | 없음 | 동적 관계학습 제거, 기각 |

## 현재 PC의 실제 상태

초기 검사에서 `Programs\Docker`를 봐 설치를 놓쳤다. 실제 per-user 경로는 다음이며 사용자의 말이 맞았다.

```text
C:\Users\kenlu\AppData\Local\Programs\DockerDesktop\Docker Desktop.exe = EXISTS
C:\Users\kenlu\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe = EXISTS
installer log: Docker Desktop 4.82.0 build 233772, 2026-07-17 installation succeeded
docker CLI: 29.6.1 build 8900f1d
Docker process: not running at audit time
```

`C:\ProgramData\DockerDesktop`만 남은 흔적이 아니라 executable과 CLI가 실제 존재한다. 다만 Desktop
engine과 image cache는 시작하지 않았으므로 아직 미확인이다.

2026-08-30 현재 official image tag 검색 결과:

```text
tiagopeixoto/graph-tool:release-3.1
displayed digest prefix: dce2c811ff1d
compressed size: 1.18 GB
tag updated 9 days ago
```

tag는 mutable하므로 실제 pull 뒤 full RepoDigest를 기록하기 전에는 고정 artifact로 보지 않는다.

## Cycle134 PASS와 남은 관문

Cycle134는 post-fit query MAP, edge ratio, sparse Read, bounded Compose, legal mass의 내부 대수를
통과했다. 남은 환경 smoke는 새 알고리즘 실험이 아니라 다음 연결부만 검사한다.

```text
typed/layered graph construction
-> nested MDL point fit
-> fitted count extraction
-> graph-tool entropy delta
-> Cycle134 exact ratio와 일치
```

toy에서만 다음을 요구한다.

- official image full digest 기록
- network off, GPU off, CPU 2, RAM 2 GiB
- WORD/SEGMENT/LITERAL cross-type block 0
- FORM/CONTEXT layer separation 보존
- same seed 두 fit의 canonical partition 및 DL 일치; 불일치면 재시도 없이 불안정 판정
- edge delta 대 exact oracle 최대오차 `<=1e-10`
- 자연 cache·1M·TRUE/SHUFFLE/TOKEN 실행 0

이 smoke 통과 전에는 natural 1M을 열지 않는다. smoke 통과도 HBR 자연 성능 성공이 아니다.

## 다음 판정

```text
현재: READY_FOR_EXPLICIT_APPROVAL__CYCLE136_EXISTING_DOCKER_CPU_ENV_SMOKE_ONLY
완료된 작업: exact smoke code/command/artifact manifest 작성
금지: 새 승인 전 Docker 시작, image inspect/pull/run, code 작성, 자연자료, GPU
```

실행 manifest: `GLIM4_P_CONTINUOUS_SEARCH_CYCLE136_HBR_CL_EXISTING_DOCKER_ENV_SMOKE_MANIFEST_2026-08-30.md`

## 근거

- https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.inference.minimize_nested_blockmodel_dl.html
- https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.inference.LayeredBlockState.html
- https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.inference.BlockState.html
- https://graph-tool.skewed.de/static/docs/stable/demos/inference/inference.html
- https://graph-tool.skewed.de/installation.html
- https://arxiv.org/abs/1310.4378
- https://hub.docker.com/r/tiagopeixoto/graph-tool/tags
