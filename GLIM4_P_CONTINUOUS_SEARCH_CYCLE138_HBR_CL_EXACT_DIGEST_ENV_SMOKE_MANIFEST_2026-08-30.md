# GLIM4-P 연속탐색 Cycle 138 — HBR-CL exact-digest environment smoke manifest

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
판정: `BLOCKED_PCLABEL_PROPERTY_TYPE__ONE_RUN_SEALED`

```text
ALGORITHM_AUTHORITY = CYCLE132_UNCHANGED
ALGEBRA_TOY = CYCLE134_PASS
INFRA_EVIDENCE = CYCLE136_BLOCKED_BEFORE_FIT
ROUTE_AUDIT = CYCLE137_INFRA_MISMATCH_CONFIRMED
V1_ARTIFACTS = SEALED_READ_ONLY
V2_CODE = WRITTEN_AND_SEALED
V2_CODE_SHA256 = F7F598A9FE77B1EF67718F0E262869FDAE0AB48F521A3C1528AA92CB188EA66F
V2_RUN = ONE_RUN_BLOCKED_BEFORE_FIT
V2_RESULT_SHA256 = B5672E684568084AFD456385481429E2AB236D6C4BD5F17FEEAE70201B26B549
NATURAL_DATA = FORBIDDEN
GPU = FORBIDDEN
```

## 실행 후 정정

사용자가 이 thread 범위의 code/CPU 진행을 승인해 V2를 exact digest로 한 번 실행했다. image/version,
OpenMP 2 threads, network/GPU/natural-data 관문은 통과했지만 첫 `LayeredBlockState` 생성 중
`pclabel`의 `int32_t` property와 binding이 요구한 `long` property가 맞지 않아 fit 전에 종료했다.

이는 HBR-CL 반례가 아니라 harness 호환 실패다. V2는 봉인하며, 공식 type 계약을 확인하기 전에는
수정·재실행하지 않는다.

## 단일 변경

V1 code를 수정하지 않는다. 승인 뒤 별도 V2 code를 만들며 허용되는 차이는 아래 셋뿐이다.

```text
schema:
  GLIM4_P_HBR_CL_GRAPH_TOOL_ENV_SMOKE_V1
  -> GLIM4_P_HBR_CL_GRAPH_TOOL_ENV_SMOKE_V2

image identity gate:
  prefix match
  -> exact full RepoDigest equality

runtime version gate:
  startswith("3.1")
  -> exact equality
     "3.2dev (commit a47274af, Fri Jul 17 16:10:20 2026 +0300)"
```

toy graph, seed `4_129_001`, 두 번의 exact nested fit call, OpenMP 2 threads, partition/DL stability,
100 edge-ratio cases, network/GPU/natural-data gates, 240초 hard wall은 V1과 byte-equivalent logic으로
유지한다. 결과 뒤 수식, seed, graph, version, 자원을 바꾸지 않는다.

## 새 artifact

```text
D:\글림파일들\GLIM4_P_HBR_CL_GRAPH_TOOL_ENV_SMOKE_V2.py
D:\글림파일들\.hbr_cl_graph_tool_env_smoke_v2\glim4_p_hbr_cl_graph_tool_env_smoke_v2_results.json
D:\글림파일들\GLIM4_P_HBR_CL_GRAPH_TOOL_ENV_SMOKE_V2_VERDICT_2026-08-30.md
```

하나라도 존재하면 `BLOCKED_ARTIFACT_EXISTS`로 멈춘다. V1 code, result, verdict는 수정하지 않는다.
V2 code와 verdict는 `apply_patch`, result는 container code의 atomic replace만 허용한다.

## 고정 image

```text
RepoDigest:
  tiagopeixoto/graph-tool@sha256:dce2c811ff1dcea8f796dd19ce36c885b8ac384a8d08691ea10ed49dc2d2dfd0
runtime version:
  3.2dev (commit a47274af, Fri Jul 17 16:10:20 2026 +0300)
```

tag는 실행에 쓰지 않는다. local image의 full RepoDigest가 위 값과 다르면 pull이나 대체 없이 멈춘다.

## 정확한 host preview

```powershell
$glimDocker = 'C:\Users\kenlu\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'
$glimImage = 'tiagopeixoto/graph-tool@sha256:dce2c811ff1dcea8f796dd19ce36c885b8ac384a8d08691ea10ed49dc2d2dfd0'
$glimTag = 'tiagopeixoto/graph-tool:release-3.1'
$glimCode = 'D:\글림파일들\GLIM4_P_HBR_CL_GRAPH_TOOL_ENV_SMOKE_V2.py'
$glimOut = 'D:\글림파일들\.hbr_cl_graph_tool_env_smoke_v2'
$glimResult = 'D:\글림파일들\.hbr_cl_graph_tool_env_smoke_v2\glim4_p_hbr_cl_graph_tool_env_smoke_v2_results.json'
$glimVerdict = 'D:\글림파일들\GLIM4_P_HBR_CL_GRAPH_TOOL_ENV_SMOKE_V2_VERDICT_2026-08-30.md'

foreach ($glimPath in @($glimCode,$glimOut,$glimVerdict)) {
  if (Test-Path -LiteralPath $glimPath) { throw 'BLOCKED_ARTIFACT_EXISTS' }
}

$glimDigest = & $glimDocker image inspect --format '{{index .RepoDigests 0}}' $glimTag
if ($LASTEXITCODE -ne 0) { throw 'BLOCKED_PINNED_IMAGE_ABSENT' }
if ($glimDigest -ne $glimImage) { throw 'BLOCKED_IMAGE_DIGEST_CHANGED' }
```

이 preflight 뒤 V2 code를 `apply_patch`로 한 번 만들고, V1과의 diff가 위 세 변경 밖에 없는지
검사한다. code SHA-256을 기록한 뒤 output directory를 만들고 다음 container를 정확히 한 번 실행한다.

```powershell
$glimArgs = @(
  'run','--rm','--name','glim4-p-hbr-cl-env-smoke-v2',
  '--network','none','--memory','2g','--cpus','2','--pids-limit','256',
  '--cap-drop','ALL','--security-opt','no-new-privileges','--read-only',
  '--tmpfs','/tmp:rw,noexec,nosuid,size=128m',
  '--mount','type=bind,src=D:\글림파일들,dst=/work,readonly',
  '--mount','type=bind,src=D:\글림파일들\.hbr_cl_graph_tool_env_smoke_v2,dst=/out',
  '--env','OMP_NUM_THREADS=2','--env','OPENBLAS_NUM_THREADS=1',
  '--user','user',$glimImage,
  'python','/work/GLIM4_P_HBR_CL_GRAPH_TOOL_ENV_SMOKE_V2.py',
  '--output','/out/glim4_p_hbr_cl_graph_tool_env_smoke_v2_results.json',
  '--expected-digest',$glimImage
)
& $glimDocker @glimArgs
if ($LASTEXITCODE -ne 0) { throw 'BLOCKED_ENV_SMOKE_V2_PROCESS_FAILED' }
if (-not (Test-Path -LiteralPath $glimResult)) { throw 'BLOCKED_RESULT_MISSING' }
```

## 고정 gate

```text
graph_tool_version == exact registered version
image_digest == exact registered RepoDigest
openmp_enabled == true
configured_threads == 2
node_type_cross_block_count == 0
layer_count == 2
independent_layers == true
fit_runs == 2
canonical_bottom_partition_equal == true
description_length_abs_diff <= 1e-10
edge_ratio_cases == 100
edge_ratio_max_abs_error <= 1e-10
natural_files_opened == 0
gpu_visible == false
network_inside_container == false
elapsed_seconds <= 240
```

모두 통과할 때만 `PASS_GRAPH_TOOL_ENV__READY_FOR_SEPARATE_NATURAL_1M_PREREG`다. 실패하면 단일
`BLOCKED_*` 결과를 기록하고 V2도 봉인한다. 자동 수정·재시도·다른 image·자연자료·GPU는 없다.

## 승인 관문

아래와 동등하게 V2 code 작성과 pinned-digest CPU container 단발 retry를 모두 명시한 새 승인만 유효하다.

```text
HBR-CL exact-digest V2 코드 작성과 CPU smoke 1회 재실행만 승인
```
