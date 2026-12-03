# GLIM4-P 연속탐색 Cycle 134 — HBR-CL 순수 Python 독립 대수 toy 사전등록

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
사전 판정: `READY_FOR_EXPLICIT_APPROVAL__PURE_PYTHON_ALGEBRA_TOY_ONLY`  
실행 후 판정: `PASS_ALGEBRA_TOY__PARTITION_FITTER_STILL_UNVALIDATED`

```text
ALGORITHM_AUTHORITY = CYCLE132
DOCKER_ROUTE = SUPERSEDED_BEFORE_EXECUTION
TOY_CODE = WRITTEN__SHA256_5989fdb945cef1633ccd2666441ebdd3f496f78fef21b23695a5492b1269fbdd
TOY_RUN = PASS__ONE_RUN__24.894513300037943_SECONDS
NATURAL_DATA = FORBIDDEN
PARTITION_FIT = FORBIDDEN
GPU = FORBIDDEN
```

결과 판정서: `GLIM4_P_HBR_CL_PURE_PYTHON_TOY_VERDICT_2026-08-30.md`  
결과 JSON SHA-256: `3b8802e14dc1c7c536643c66f330c40a17c98327d21dfec65384ceffa41b75b7`

Cycle 132의 HBR-CL 가설을 바꾸지 않는다. Cycle 133의 Docker/graph-tool 경로는 실행 전에
철회한다. 이번 toy는 외부 패키지 없이 post-fit `Read`, bounded `Compose`, `LegalOutput`의
대수만 독립적으로 반증한다.

## 사용자 지시 잠금

```text
목표:
  Docker 없이 HBR-CL 핵심 대수가 내부적으로 정확한지 가장 싸게 죽인다.

반드시 지킬 것:
  문자-비트 직접 치환, GLIM-C 합법 실행, Cycle132의 State/Write/Compose/Read/Credit/LegalOutput,
  과거 실패 반복 금지, 결과 전 사전등록을 유지한다.

하면 안 되는 것:
  Docker, graph-tool, 패키지 설치, 자연 cache, partition fit, 학습, GPU, 1M/10M/50M,
  실패 뒤 식 수정·seed 재시도.

이번에 허가된 범위:
  이 문서 작성까지. 아래 exact preview 뒤 새 명시승인 전에는 code/run 0.
```

## 이 toy가 검증하는 것과 못 하는 것

검증한다.

1. Cycle131의 `L_r(h)` MAP 식과 exact rising-factorial weight가 같은 block을 고른다.
2. Cycle131의 `u(w|h)`가 unsimplified factorial state-weight ratio와 exact하게 같다.
3. sparse trie `M(node|h)`가 모든 known word의 `u` 전수합과 exact하게 같다.
4. Cycle132의 `length mod 64 + last 63 events` Compose가 identity와 associativity를 만족한다.
5. base/HBR mixture가 prefix-free legal tree 전체에서 확률질량 1을 보존한다.

검증하지 못한다.

- graph-tool의 entropy convention/API와 수치 일치
- nested layered SBM partition fit과 optimizer 결정성
- TRUE/SHUFFLE/TOKEN 자연 귀속
- BPC, 압축, 속도, 메모리, 전력, Transformer 우위

따라서 PASS의 뜻은 오직
`PASS_ALGEBRA_TOY__PARTITION_FITTER_STILL_UNVALIDATED`다. PASS 뒤에도 자연 1M과 GPU는 금지다.

## 독립 exact oracle

현재 query segment `q`가 block `r`, candidate word `w`가 block `s`에 있을 때 다음 정수를 둔다.

```text
E  = e_rs + c_s       R  = e_r + m       S  = e_s + c_s
Dq = m                Dw = k_w + a_w     A  = a_w
```

간소화한 `u`를 oracle에 재사용하지 않는다. Python `int`, `math.factorial`, `fractions.Fraction`으로
다음 unsimplified state weight를 먼저 직접 계산한다.

```text
J(E,R,S,Dq,Dw,A) = E! Dq! Dw! / (R! S! A!)

u_oracle = J(E+1,R+1,S+1,Dq+1,Dw+1,A+1) / J(E,R,S,Dq,Dw,A)
u_formula = (E+1)(Dq+1)(Dw+1) / ((R+1)(S+1)(A+1))
```

두 값은 `Fraction`으로 bit-exact해야 한다. MAP oracle도 `lgamma` 식을 되풀이하지 않고
`n_r/N_segment * prod_s rising(e_rs+1,c_s) / rising(e_r+1,m)`을 exact `Fraction`으로 계산한다.
float log 식의 argmax와 exact argmax가 같아야 하며 tie-break도 고정한다.

이 oracle은 Cycle132가 채택한 local combinatorial law의 내부 대수 검증이다. 특정 외부
partition fitter와 동일하다는 증거로 확대하지 않는다.

## 고정 runtime과 산출물

확인된 runtime:

```text
C:\Users\kenlu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe
Python 3.12.13, 64-bit
외부 package 0, 표준라이브러리만 사용
```

승인 뒤 생성할 파일:

```text
D:\글림파일들\GLIM4_P_HBR_CL_PURE_PYTHON_TOY.py
D:\글림파일들\.hbr_cl_pure_python_toy\glim4_p_hbr_cl_pure_python_toy_results.json
D:\글림파일들\GLIM4_P_HBR_CL_PURE_PYTHON_TOY_VERDICT_2026-08-30.md
```

하나라도 이미 있으면 덮어쓰지 않고 `BLOCKED_ARTIFACT_EXISTS`로 멈춘다. code와 verdict는
`apply_patch`로만 만들고 result JSON은 code가 임시 파일 뒤 `os.replace`로 쓴다.

## 정확한 실행 preview

code 작성 뒤 SHA-256을 기록하고 다음 명령 한 번만 실행한다.

```powershell
$glimPy = 'C:\Users\kenlu\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$glimCode = 'D:\글림파일들\GLIM4_P_HBR_CL_PURE_PYTHON_TOY.py'
$glimOut = 'D:\글림파일들\.hbr_cl_pure_python_toy'
$glimResult = 'D:\글림파일들\.hbr_cl_pure_python_toy\glim4_p_hbr_cl_pure_python_toy_results.json'

$glimMustBeAbsent = @($glimCode, $glimOut,
  'D:\글림파일들\GLIM4_P_HBR_CL_PURE_PYTHON_TOY_VERDICT_2026-08-30.md')
foreach ($glimPath in $glimMustBeAbsent) {
  if (Test-Path -LiteralPath $glimPath) { throw 'BLOCKED_ARTIFACT_EXISTS' }
}

# 이 absence check 뒤 code는 apply_patch로 한 번만 생성한다.
New-Item -ItemType Directory -Path $glimOut
$glimCodeSha = (Get-FileHash -LiteralPath $glimCode -Algorithm SHA256).Hash.ToLowerInvariant()

$glimProcess = Start-Process -FilePath $glimPy -PassThru -NoNewWindow `
  -ArgumentList @('-I','-X','utf8',$glimCode,'--output',$glimResult)
if (-not $glimProcess.WaitForExit(120000)) {
  $glimProcess.Kill($true)
  throw 'BLOCKED_TOY_TIMEOUT_120S'
}
if ($glimProcess.ExitCode -ne 0) { throw 'BLOCKED_TOY_PROCESS_FAILED' }
if (-not (Test-Path -LiteralPath $glimResult)) { throw 'BLOCKED_RESULT_MISSING' }
```

실제 실행에서는 absence check와 code 생성 순서를 분리한다. `Start-Process`는 위 code 생성이
끝난 뒤 한 번만 호출한다. Docker process, network API, CUDA library를 호출하지 않는다.

## result schema와 문턱

```text
schema = GLIM4_P_HBR_CL_PURE_PYTHON_TOY_V1
candidate = GLIM4-P/HBR-CL
seed = 4129001
python_version = 3.12.13
code_sha256
elapsed_seconds <= 120
stdlib_only = true
natural_files_opened = 0
docker_used = false
gpu_modules_imported = false

gates.query_map_cases == 1000
gates.query_map_exact_agreement == true
gates.edge_ratio_cases == 1000
gates.edge_ratio_fraction_exact == true
gates.trie_nodes_checked > 0
gates.trie_fraction_exact == true
gates.compose_cases == 10000
gates.compose_identity_exact == true
gates.compose_associativity_exact == true
gates.legal_tree_cases == 1000
gates.legal_mass_fraction_exact == true
gates.legal_mass_float_max_error <= 1e-12
gates.causal_write_cases == 1000
gates.target_not_read_before_write == true
```

모든 gate가 동시에 맞을 때만
`PASS_ALGEBRA_TOY__PARTITION_FITTER_STILL_UNVALIDATED`다. 첫 불일치는 해당 필요조건 하나로
`BLOCKED_*`를 기록하고 중단한다. 식, seed, case 수를 바꿔 자동 재시도하지 않는다.

## 자원과 승인 관문

```text
예상 시간: 1분 이내
hard wall: 120초
CPU: 1 process
RAM: 512 MiB 미만 예상, 실측 기록
GPU: 0
network: 호출 code path 0
natural data: 0
```

아래 문구와 동등하게 code 작성과 단발 CPU 실행을 모두 명시한 새 승인만 유효하다.

```text
HBR-CL 순수 Python 독립 toy 코드 작성·CPU 단발 실행만 승인
```

이 승인은 partition fitter 구현·설치, graph-tool, Docker, 자연 1M, GPU, 실패 뒤 수리를 허용하지 않는다.
