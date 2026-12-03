# GLIM4-P 연속탐색 Cycle 136 — HBR-CL 기존 Docker fitter 환경 smoke manifest

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
판정: `BLOCKED_GRAPH_TOOL_VERSION__ONE_RUN_SEALED`

```text
ALGORITHM_AUTHORITY = CYCLE132
ALGEBRA_TOY = PASS_CYCLE134
FITTER_ROUTE = CYCLE135_EXISTING_DOCKER_GRAPH_TOOL
DOCKER_INSTALL = FORBIDDEN
DOCKER_DESKTOP_START = USER_STARTED__CLI_VERIFIED
IMAGE_INSPECT_PULL = LOCAL_ABSENT__PULL_ONCE__DIGEST_MATCH
SMOKE_CODE = WRITTEN__SHA256_2b3547bc115c4661bc483af368756fa87238c91cac140ef5f2aa0eec7f9b1576
SMOKE_RUN = ONE_RUN__BLOCKED_GRAPH_TOOL_VERSION
NATURAL_DATA = FORBIDDEN
GPU = FORBIDDEN
```

## 실행 판정

사용자가 Docker Desktop을 시작한 뒤 CLI server `29.6.1`을 확인했다. local image는 없었고,
사전등록한 `tiagopeixoto/graph-tool:release-3.1`을 정확히 한 번 pull했다. full RepoDigest는
`sha256:dce2c811ff1dcea8f796dd19ce36c885b8ac384a8d08691ea10ed49dc2d2dfd0`으로 pin과 일치했다.

CPU-only container를 정확히 한 번 실행했으나 image 내부 `graph_tool.__version__`이
`3.2dev (commit a47274af, Fri Jul 17 16:10:20 2026 +0300)`였다. 고정 gate인 `starts with 3.1`을
통과하지 못해 `0.002891442s`에 `BLOCKED_GRAPH_TOOL_VERSION`으로 종료했다. fit, edge-ratio 검사는
시작되지 않았고 자연자료·GPU는 0이다. 실패 뒤 version gate 수정, 다른 image 대체, 재실행은 하지 않았다.

result SHA-256은 `1f6b04eb3bf40d0ad82a8116419209b921350e80ff7a4d3df6b42d4203fe2644`다.
`--rm` 뒤 동일 이름 container가 남지 않은 것도 확인했다.

## 범위

기존 per-user Docker Desktop과 official graph-tool image를 이용해 Cycle132의 fitter 연결부만 검사한다.
Docker를 새로 설치·업데이트·재설정하지 않는다. natural graph fit, 1M, TRUE/SHUFFLE/TOKEN, GPU는
실행하지 않는다.

현재 확인된 host:

```text
Docker Desktop executable:
  C:\Users\kenlu\AppData\Local\Programs\DockerDesktop\Docker Desktop.exe
Docker CLI:
  C:\Users\kenlu\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe
CLI version:
  29.6.1 build 8900f1d
install log:
  Docker Desktop 4.82.0 build 233772, installation succeeded 2026-07-17
current process:
  stopped
```

## 승인 뒤 생성할 artifact

```text
D:\글림파일들\GLIM4_P_HBR_CL_GRAPH_TOOL_ENV_SMOKE.py
D:\글림파일들\.hbr_cl_graph_tool_env_smoke\glim4_p_hbr_cl_graph_tool_env_smoke_results.json
D:\글림파일들\GLIM4_P_HBR_CL_GRAPH_TOOL_ENV_SMOKE_VERDICT_2026-08-30.md
```

하나라도 존재하면 덮어쓰지 않고 `BLOCKED_ARTIFACT_EXISTS`로 멈춘다. code와 verdict는
`apply_patch`, result는 container code의 atomic replace만 허용한다.

## image pin과 network

```text
image tag: tiagopeixoto/graph-tool:release-3.1
official displayed digest prefix: dce2c811ff1d
compressed size: 1.18 GB
```

engine 시작 뒤 local image를 먼저 inspect한다. 없을 때만 위 tag를 정확히 한 번 pull한다. pull 뒤
full `RepoDigest`가 `tiagopeixoto/graph-tool@sha256:dce2c811ff1d...`가 아니면 실행하지 않는다.
다른 tag/image로 자동 대체하지 않는다.

## 정확한 host preview

```powershell
$glimDockerDesktop = 'C:\Users\kenlu\AppData\Local\Programs\DockerDesktop\Docker Desktop.exe'
$glimDocker = 'C:\Users\kenlu\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe'
$glimImage = 'tiagopeixoto/graph-tool:release-3.1'
$glimCode = 'D:\글림파일들\GLIM4_P_HBR_CL_GRAPH_TOOL_ENV_SMOKE.py'
$glimOut = 'D:\글림파일들\.hbr_cl_graph_tool_env_smoke'
$glimResult = 'D:\글림파일들\.hbr_cl_graph_tool_env_smoke\glim4_p_hbr_cl_graph_tool_env_smoke_results.json'

$glimMustBeAbsent = @($glimCode, $glimOut,
  'D:\글림파일들\GLIM4_P_HBR_CL_GRAPH_TOOL_ENV_SMOKE_VERDICT_2026-08-30.md')
foreach ($glimPath in $glimMustBeAbsent) {
  if (Test-Path -LiteralPath $glimPath) { throw 'BLOCKED_ARTIFACT_EXISTS' }
}

if (-not (Test-Path -LiteralPath $glimDockerDesktop)) { throw 'BLOCKED_DOCKER_DESKTOP_MISSING' }
if (-not (Test-Path -LiteralPath $glimDocker)) { throw 'BLOCKED_DOCKER_CLI_MISSING' }

Start-Process -FilePath $glimDockerDesktop -WindowStyle Hidden
$glimReady = $false
for ($glimTry = 0; $glimTry -lt 150; $glimTry++) {
  & $glimDocker version --format '{{.Server.Version}}'
  if ($LASTEXITCODE -eq 0) { $glimReady = $true; break }
  Start-Sleep -Seconds 2
}
if (-not $glimReady) { throw 'BLOCKED_DOCKER_ENGINE_NOT_READY_300S' }

& $glimDocker image inspect $glimImage *> $null
if ($LASTEXITCODE -ne 0) {
  & $glimDocker pull $glimImage
  if ($LASTEXITCODE -ne 0) { throw 'BLOCKED_GRAPH_TOOL_PULL_FAILED' }
}

$glimDigest = & $glimDocker image inspect --format '{{index .RepoDigests 0}}' $glimImage
if (-not $glimDigest.StartsWith('tiagopeixoto/graph-tool@sha256:dce2c811ff1d')) {
  throw 'BLOCKED_IMAGE_DIGEST_CHANGED'
}
```

위 preflight 뒤 smoke code를 `apply_patch`로 한 번만 만든다. code SHA-256을 기록하고 다음 container를
정확히 한 번 실행한다.

```powershell
New-Item -ItemType Directory -Path $glimOut
$glimCodeSha = (Get-FileHash -LiteralPath $glimCode -Algorithm SHA256).Hash.ToLowerInvariant()

$glimArgs = @(
  'run','--rm','--name','glim4-p-hbr-cl-env-smoke',
  '--network','none','--memory','2g','--cpus','2','--pids-limit','256',
  '--cap-drop','ALL','--security-opt','no-new-privileges','--read-only',
  '--tmpfs','/tmp:rw,noexec,nosuid,size=128m',
  '--mount','type=bind,src=D:\글림파일들,dst=/work,readonly',
  '--mount','type=bind,src=D:\글림파일들\.hbr_cl_graph_tool_env_smoke,dst=/out',
  '--env','OMP_NUM_THREADS=2','--env','OPENBLAS_NUM_THREADS=1',
  '--user','user',$glimImage,
  'python','/work/GLIM4_P_HBR_CL_GRAPH_TOOL_ENV_SMOKE.py',
  '--output','/out/glim4_p_hbr_cl_graph_tool_env_smoke_results.json',
  '--expected-digest',$glimDigest
)
& $glimDocker @glimArgs
if ($LASTEXITCODE -ne 0) { throw 'BLOCKED_ENV_SMOKE_PROCESS_FAILED' }
if (-not (Test-Path -LiteralPath $glimResult)) { throw 'BLOCKED_RESULT_MISSING' }
```

container hard wall은 code 내부 240초다. 초과·API mismatch·fit 불안정·score mismatch 뒤에는
자원, seed, image, 식을 바꿔 자동 재시도하지 않는다.

## 고정 toy graph와 관문

seed `4_129_001`로 작은 undirected weighted multigraph 하나를 code 내부에서 결정적으로 만든다.

```text
node types: WORD 8, SEGMENT 6, LITERAL 8
layers: FORM=0, CONTEXT=1
FORM: WORD--LITERAL only
CONTEXT: SEGMENT--WORD only
edge multiplicity: positive integer
```

두 번 모두 다음 exact call을 사용한다.

```python
gt.seed_rng(4_129_001)
gt.minimize_nested_blockmodel_dl(
    graph,
    base_state=gt.LayeredBlockState,
    base_state_args=dict(
        ec=edge_layer,
        eweight=edge_multiplicity,
        pclabel=node_type,
        independent=True,
        deg_corr=True,
    ),
    simple_init=False,
    refine=True,
    epsilon=0.001,
)
```

고정 gate:

```text
graph_tool_version starts with 3.1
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

모두 통과할 때만 `PASS_GRAPH_TOOL_ENV__READY_FOR_SEPARATE_NATURAL_1M_PREREG`다. 이는 environment/API
PASS일 뿐 자연 성능 PASS가 아니다.

## 승인 관문

아래와 동등하게 code 작성, 기존 Docker 시작, image가 없을 때의 1회 pull, CPU container 단발 실행을
모두 명시한 새 승인만 유효하다.

```text
HBR-CL graph-tool smoke 코드 작성·기존 Docker Desktop 시작·release-3.1 조건부 pull·CPU toy 1회 실행만 승인
```

이 승인은 Docker 설치·업데이트, 다른 image, 자연자료, 1M/10M/50M, GPU, 실패 뒤 재시도를 허용하지 않는다.
