# GLIM4-P 연속탐색 Cycle 133 — HBR-CL 승인·실행 manifest

후속 판정: `SUPERSEDED_BY_CYCLE134__DOCKER_ROUTE_WITHDRAWN_BEFORE_EXECUTION`  
이 문서의 설치·container 명령은 실행권이 없다. code/install/pull/run은 모두 0이었으며,
현재 권위는 Cycle 134의 순수 Python 독립 대수 toy 사전등록이다.

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
판정: `READY_FOR_EXPLICIT_APPROVAL__ONE_INSTALL_AND_TOY_SMOKE_ONLY`

```text
ALGORITHM_AUTHORITY = CYCLE132
INSTALLER = NOT_DOWNLOADED
SYSTEM_INSTALL = NOT_RUN
SMOKE_CODE = NOT_WRITTEN
TOY_SMOKE = NOT_RUN
NATURAL_1M = FORBIDDEN
GPU = FORBIDDEN
```

Cycle132의 가설·수식·관문은 바꾸지 않는다. 이 문서는 `glim-experiment`의
`정확한 명령/예상 시간/GPU/산출물` 누락만 채운다. 새 가설이나 결과 뒤 수리판이 아니다.

## 현재 live preflight

2026-08-30 재확인:

```text
docker = MISSING
winget = MISSING
conda = MISSING
mamba = MISSING
pixi = MISSING
curl.exe = C:\WINDOWS\system32\curl.exe
WSL = 2.6.3.0
Windows = 10.0.26200.9168
C free = 51.10 GiB
D free = 75.91 GiB
toy code/result = ABSENT
```

official current pin:

```text
Docker Desktop: 4.88.1, Windows x86_64 build 237512
installer SHA-256: 89fe3d80a326a2ad521de09b5a89ef04d10c60593604b344f11f433ca7f1f6f0
graph-tool image tag: tiagopeixoto/graph-tool:release-3.1
expected digest prefix before pull: dce2c811ff1d
compressed image size: 1.18 GB
```

tag는 immutable pin이 아니므로 pull 뒤 full RepoDigest가 위 prefix와 다르면 실행하지 않고
`BLOCKED_IMAGE_TAG_CHANGED`로 멈춘다. 다른 image/tag/version으로 자동 대체하지 않는다.

## 권한 잠금

이 manifest를 읽거나 과거 `ㄱㄱ`를 한 사실은 실행권이 아니다. 아래 문구와 동등하게 system install,
Docker 라이선스 동의, smoke code 작성, toy container 실행을 모두 명시한 새 승인만 유효하다.

```text
Docker Desktop 4.88.1 설치·라이선스 동의·HBR-CL toy smoke만 승인
```

이 승인은 다음을 허용하지 않는다.

- frozen natural cache graph build/fit/score
- 1M/10M/50M
- GPU
- 다른 dependency/image 설치
- formula mismatch 뒤 수리·재시도
- Docker 설정의 unrelated 변경

## 승인 뒤 생성할 파일

기존 파일이 하나라도 있으면 덮어쓰지 않고 `BLOCKED_ARTIFACT_EXISTS`로 멈춘다.

```text
D:\글림파일들\GLIM4_P_HBR_CL_TOY_SMOKE.py
D:\글림파일들\.hbr_cl_toy_smoke\glim4_p_hbr_cl_toy_smoke_results.json
D:\글림파일들\GLIM4_P_HBR_CL_TOY_SMOKE_VERDICT_2026-08-30.md
D:\글림파일들\.tooling\DockerDesktopInstaller-4.88.1-237512.exe
```

code는 `apply_patch`로만 만든다. result JSON은 smoke가 직접 쓰며, verdict는 result를 읽은 뒤
`apply_patch`로 만든다. installer와 pulled image는 실패해도 자동 삭제하지 않아 증거와 설치상태를 보존한다.

code 작성 전 exact absence check:

```powershell
$glimMustBeAbsent = @(
  'D:\글림파일들\GLIM4_P_HBR_CL_TOY_SMOKE.py',
  'D:\글림파일들\.hbr_cl_toy_smoke',
  'D:\글림파일들\GLIM4_P_HBR_CL_TOY_SMOKE_VERDICT_2026-08-30.md',
  'D:\글림파일들\.tooling\DockerDesktopInstaller-4.88.1-237512.exe'
)
foreach ($glimAbsentPath in $glimMustBeAbsent) {
  if (Test-Path -LiteralPath $glimAbsentPath) { throw 'BLOCKED_ARTIFACT_EXISTS' }
}
```

## 정확한 host 명령

승인 직후 live state를 다시 확인한다. 환경이 달라졌으면 아래 명령을 수정하지 않고 멈춘다.

```powershell
$glimToolingDir = 'D:\글림파일들\.tooling'
$glimInstaller = 'D:\글림파일들\.tooling\DockerDesktopInstaller-4.88.1-237512.exe'
$glimInstallerUrl = 'https://desktop.docker.com/win/main/amd64/237512/Docker%20Desktop%20Installer.exe'
$glimExpectedSha = '89fe3d80a326a2ad521de09b5a89ef04d10c60593604b344f11f433ca7f1f6f0'

New-Item -ItemType Directory -Path $glimToolingDir -Force
curl.exe --fail --location --max-time 1800 --output $glimInstaller $glimInstallerUrl
$glimActualSha = (Get-FileHash -LiteralPath $glimInstaller -Algorithm SHA256).Hash.ToLowerInvariant()
if ($glimActualSha -ne $glimExpectedSha) { throw 'BLOCKED_INSTALLER_SHA_MISMATCH' }

$glimInstallProcess = Start-Process -FilePath $glimInstaller -Wait -PassThru -WindowStyle Hidden `
  -ArgumentList @('install','--user','--backend=wsl-2','--accept-license','--no-windows-containers')
if ($glimInstallProcess.ExitCode -ne 0) { throw 'BLOCKED_DOCKER_INSTALL_FAILED' }

$glimDockerRoot = Join-Path $env:LOCALAPPDATA 'Programs\DockerDesktop'
$glimDockerDesktop = Join-Path $glimDockerRoot 'Docker Desktop.exe'
$glimDockerExe = Join-Path $glimDockerRoot 'resources\bin\docker.exe'
if (-not (Test-Path -LiteralPath $glimDockerDesktop)) { throw 'BLOCKED_DOCKER_DESKTOP_EXE_MISSING' }
if (-not (Test-Path -LiteralPath $glimDockerExe)) { throw 'BLOCKED_DOCKER_CLI_MISSING' }

Start-Process -FilePath $glimDockerDesktop -WindowStyle Hidden
$glimDockerReady = $false
for ($glimReadyTry = 0; $glimReadyTry -lt 150; $glimReadyTry++) {
  & $glimDockerExe version --format '{{.Server.Version}}'
  if ($LASTEXITCODE -eq 0) { $glimDockerReady = $true; break }
  Start-Sleep -Seconds 2
}
if (-not $glimDockerReady) { throw 'BLOCKED_DOCKER_ENGINE_NOT_READY_300S' }

& $glimDockerExe pull 'tiagopeixoto/graph-tool:release-3.1'
if ($LASTEXITCODE -ne 0) { throw 'BLOCKED_GRAPH_TOOL_PULL_FAILED' }
$glimRepoDigest = & $glimDockerExe image inspect --format '{{index .RepoDigests 0}}' `
  'tiagopeixoto/graph-tool:release-3.1'
if (-not $glimRepoDigest.StartsWith('tiagopeixoto/graph-tool@sha256:dce2c811ff1d')) {
  throw 'BLOCKED_IMAGE_TAG_CHANGED'
}
```

Docker 설치가 reboot/UAC/interactive input을 요구하면 자동 우회하지 않고
`BLOCKED_DOCKER_INTERACTIVE_OR_REBOOT_REQUIRED`로 멈춘다.

## 정확한 toy container 명령

smoke code를 `apply_patch`로 만든 뒤 SHA-256을 기록하고 다음만 실행한다.

```powershell
$glimToyCode = 'D:\글림파일들\GLIM4_P_HBR_CL_TOY_SMOKE.py'
$glimToyOut = 'D:\글림파일들\.hbr_cl_toy_smoke'
if (Test-Path -LiteralPath $glimToyOut) { throw 'BLOCKED_ARTIFACT_EXISTS' }
New-Item -ItemType Directory -Path $glimToyOut
$glimToyCodeSha = (Get-FileHash -LiteralPath $glimToyCode -Algorithm SHA256).Hash.ToLowerInvariant()

$glimDockerArgs = @(
  'run','--rm','--name','glim4-p-hbr-cl-toy-smoke',
  '--network','none','--memory','2g','--cpus','2','--pids-limit','256',
  '--cap-drop','ALL','--security-opt','no-new-privileges','--read-only',
  '--tmpfs','/tmp:rw,noexec,nosuid,size=128m',
  '--mount','type=bind,src=D:\글림파일들,dst=/work,readonly',
  '--mount','type=bind,src=D:\글림파일들\.hbr_cl_toy_smoke,dst=/out',
  '--env','OMP_NUM_THREADS=1','--env','OPENBLAS_NUM_THREADS=1',
  '--user','user','tiagopeixoto/graph-tool:release-3.1',
  'python','/work/GLIM4_P_HBR_CL_TOY_SMOKE.py',
  '--output','/out/glim4_p_hbr_cl_toy_smoke_results.json'
)
& $glimDockerExe @glimDockerArgs
if ($LASTEXITCODE -ne 0) { throw 'BLOCKED_TOY_SMOKE_PROCESS_FAILED' }
```

container에는 natural cache를 읽는 code path 자체를 넣지 않는다. source mount는 read-only, output 전용
directory만 read-write, network/GPU는 닫는다. Python 내부 hard wall은 240초이며 초과 시 nonzero exit다.

## result JSON 고정 schema

```text
schema = GLIM4_P_HBR_CL_TOY_SMOKE_V1
candidate = GLIM4-P/HBR-CL
seed = 4129001
graph_tool_version
python_version
image_repo_digest
code_sha256
elapsed_seconds
peak_rss_bytes

gates.node_type_constraint
gates.layer_separation
gates.edge_ratio_cases == 100
gates.edge_ratio_max_abs_error <= 1e-10
gates.trie_cases > 0
gates.trie_max_relative_error <= 1e-12
gates.compose_cases == 10000
gates.compose_identity_exact == true
gates.compose_associativity_exact == true
gates.legal_mass_max_error <= 1e-12
gates.no_network == true
gates.no_gpu == true
gates.no_natural_data == true
verdict = PASS_TOY | one registered BLOCKED_* reason
```

result가 없거나 schema/필드/type이 다르면 PASS로 해석하지 않는다. 모든 gate가 동시에 맞을 때만
`PASS_TOY__READY_FOR_SEPARATE_1M_APPROVAL`이다.

## 시간·자원·중단

```text
installer download: hard 1,800s
Docker engine ready: hard 300s
image pull: network-dependent; 한 번만 시도
toy smoke: hard 240s
toy CPU: 2
toy RAM: 2 GiB
toy GPU: 0
natural cache positions read: 0
```

같은 오류로 재시도하지 않는다. installer hash, image digest, API, formula, trie, Compose, legal mass 중
어느 필요조건이 깨졌는지 그대로 판정한다. toy PASS 뒤에도 1M 코드를 만들거나 실행하지 않는다.

## 최종 READY 감사

| 요구 | 권위 근거 | 판정 |
|---|---|---|
| 활성 GOAL 직접 연결 | Cycle132 GOAL 카드 | 충족 |
| 성공원리·근본·형식·공학 | Cycle132 카드 | 충족 |
| 실패계열 비동형·봉인 | Cycle128~132 | 충족 |
| State/Write/Compose/Read/Credit/LegalOutput | Cycle132 최종표 | 충족 |
| exact Compose 반례 | 10,000-case toy gate | 사전등록 |
| natural 적용기회 | eval support 57.258948%, beyond-4 51.853696% | 충족 |
| TRUE/SHUFFLE/TOKEN | Cycle129/131 thresholds | 사전등록 |
| 정확 명령·산출물 | 이 manifest | 충족 |
| 사용자 새 승인 | 없음 | 대기 |
| natural 성능 | 실행 전 | 미확인 |

따라서 이론 후보 도출 단계는 진짜 `READY_FOR_EXPLICIT_APPROVAL`이다. 성공 판정은 아니다.

## 공식 current 근거

- Docker Desktop 4.88.1 release/checksum: https://docs.docker.com/desktop/release-notes/
- per-user/WSL2 installer flags: https://docs.docker.com/desktop/setup/install/windows-install/
- official graph-tool Docker route: https://graph-tool.skewed.de/installation.html
- official graph-tool image tag: https://hub.docker.com/r/tiagopeixoto/graph-tool/tags
