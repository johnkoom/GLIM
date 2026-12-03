# GLIM4-P 연속탐색 Cycle 137 — HBR-CL graph-tool version 경로 감사

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
판정: `INFRA_MISMATCH_CONFIRMED__EXACT_DIGEST_RETRY_JUSTIFIED`

## 사용자 지시 잠금

```text
목표:
  GLIM FORM과 동적 CONTEXT를 shared discrete partition으로 학습하고 선택 읽는 HBR-CL의
  미검증 fitter 연결부를 반증한다.

반드시 지킬 것:
  Cycle132의 State/Write/Compose/Read/Credit/LegalOutput와 Cycle134 대수를 바꾸지 않는다.
  immutable image와 실제 runtime version을 모두 exact pin한다.

하면 안 되는 것:
  Cycle136 자동 재실행, version gate 임의 완화, 다른 image 탐색 실행, 자연자료, 1M, GPU.

이번에 허가된 범위:
  local image metadata와 공식 문서의 read-only 감사, 판정서와 새 사전등록 작성만.
```

## Cycle136의 실제 차단 위치

Cycle136은 code syntax/import, Docker, graph-tool import, OpenMP, CPU thread 수, network-none,
GPU-none까지 통과했다. 그 다음 첫 version gate에서 종료했으므로 nested fit, partition,
description length, edge-ratio는 실행되지 않았다.

```text
image tag:
  tiagopeixoto/graph-tool:release-3.1
local image ID and RepoDigest:
  sha256:dce2c811ff1dcea8f796dd19ce36c885b8ac384a8d08691ea10ed49dc2d2dfd0
runtime graph_tool.__version__:
  3.2dev (commit a47274af, Fri Jul 17 16:10:20 2026 +0300)
Cycle136 gate:
  graph_tool_version starts with 3.1
result:
  BLOCKED_GRAPH_TOOL_VERSION
```

따라서 이는 HBR-CL 반례가 아니라 environment identity predicate 반례다.

## image 계보 감사

Docker Hub의 official repository에서 `latest`와 `release-3.1`은 현재 같은 digest
`dce2c811ff1d...`를 가리킨다. local metadata도 tag, image ID, RepoDigest가 모두 같은 full digest다.
image는 2026-07-18 생성됐고 build history는 `/tmp/python-graph-tool.pkg.tar.zst`를 설치했음을 보이지만,
graph-tool package version을 선언하는 OCI label은 없다.

공식 설치 문서는 stable repository `tiagopeixoto/graph-tool`과 development repository
`tiagopeixoto/graph-tool-git`을 구분한다. 그럼에도 stable repository의 현재 binary가 `3.2dev`를
보고하므로 tag 문자열만으로 binary version을 추론할 수 없다. 원인을 package 오류라고 단정할 근거는
없고, 확인된 것은 tag 이름과 runtime version이 일치하지 않는다는 사실뿐이다.

## API와 목적함수 정적 감사

공식 graph-tool 문서의 현재 public contract는 Cycle132가 요구한 항목을 모두 유지한다.

| 요구 | 공식 contract | 판정 |
|---|---|---|
| nested MDL fit | `minimize_nested_blockmodel_dl(..., base_state, base_state_args, simple_init, refine, epsilon)` | 존재 |
| layered graph | `LayeredBlockState(g, ec, independent=True, **kwargs)` | 존재 |
| multiplicity | inherited `eweight`가 layer별 vector multiplicity로 변환됨 | 존재 |
| type constraint | `BlockState(..., pclabel=...)`은 다른 label의 동일 block clustering을 금지 | 존재 |
| degree correction | `deg_corr=True` | 존재 |
| hierarchy read | `NestedBlockState.get_bs()`, `get_levels()`, `entropy()` | 존재 |
| edge delta | `BlockState.modify_edge_dS(u,v,dm,entropy_args)` | 존재 |
| CPU parallelism | nested minimizer는 OpenMP parallel implementation | 존재 |

이는 public API 계보가 끊기지 않았다는 정적 증거다. 그러나 exact binary가 같은 결과를 낸다는 증거는
아니므로 smoke를 생략할 근거로 확대하지 않는다.

## 실패 반복 감사

```text
새 핵심 연산:
  없음. Cycle132 HBR-CL과 Cycle136 toy graph/call/gates를 그대로 유지한다.

가장 가까운 과거 계열:
  Cycle136 environment smoke.

같은 상태 불변량:
  immutable Theta, bounded online suffix monoid, fixed-partition selective Read.

실패 원인:
  tag 이름에서 runtime version을 추론한 잘못된 environment predicate.

이번 제안의 차이:
  tag를 실행 식별자로 쓰지 않고 full digest와 관측된 runtime version을 exact equality로 잠근다.
  알고리즘, 데이터, seed, graph, 자원, 성공 문턱은 바꾸지 않는다.

코드 전에 죽인 반례:
  local full digest와 Docker Hub digest가 다르면 즉시 종료한다. 현재는 exact match다.
```

같은 실패 가설의 노브 수리가 아니다. code/driver/package identity라는 새 인프라 증거가 있고,
Cycle136에서 도달하지 못한 fitter/API 증거 공백이 그대로 남아 있어 단 한 번의 별도 승인 retry 조건을
충족한다.

## 근본·형식·공학 경계

```text
근본 구조:
  canonical GLIM signed-literal FORM이 shared partition을 실제로 바꾸는지 보는 후보는 유지된다.

형식 계약:
  GLIM-C legal mass, bounded online Compose, causal predict-before-Write는 바뀌지 않는다.

공학 경로:
  CPU/OpenMP fitter environment만 검증한다. 속도·메모리·전력 우위는 주장하지 않는다.

generic 부분:
  graph-tool nested layered SBM fitter.

GLIM 고유분:
  이후 natural TRUE가 matched SHUFFLE/TOKEN보다 낮추는 legal next-bit BPC만 귀속한다.

미확인:
  exact binary fit 안정성, edge-ratio parity, ledger 압축, natural BPC, Transformer 우위 전부.
```

## 결론

Cycle136 실패는 봉인한다. 같은 artifact를 수정하거나 다시 실행하지 않는다. 다만 full digest와 실제
runtime version을 exact pin한 새 V2 smoke는 `READY_FOR_APPROVAL`로 사전등록할 수 있다. 새 승인 전
code/run은 0이다.

## 공식 근거

- https://hub.docker.com/r/tiagopeixoto/graph-tool/tags
- https://graph-tool.skewed.de/installation.html
- https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.inference.minimize_nested_blockmodel_dl.html
- https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.inference.LayeredBlockState.html
- https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.inference.BlockState.html
- https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.inference.NestedBlockState.html

