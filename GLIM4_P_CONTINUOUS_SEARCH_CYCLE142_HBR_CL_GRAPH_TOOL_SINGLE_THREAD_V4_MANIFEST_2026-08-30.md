# GLIM4-P 연속탐색 Cycle 142 — graph-tool single-thread V4 manifest

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
판정: `BLOCKED_SINGLE_THREAD_SEGFAULT__CURRENT_LAYERED_ROUTE_CLOSED`

## code 차이

V3를 수정하지 않고 별도 V4를 만든다. 허용 차이는 다음뿐이다.

```text
schema: V3 -> V4
gt.openmp_set_num_threads: 2 -> 1
configured_threads gate: 2 -> 1
```

graph, seed, `int64_t` map, LayeredBlockState, fit 2회, 수식, edge-ratio, digest와 runtime은 그대로다.

```text
V4_CODE_SHA256 = BE385818480E0F3B0EFE31E42A818AFFB2BA4E9D9E5EFEEBF51388426ED0F10E
V3_TO_V4_DIFF = EXACTLY_SCHEMA_PLUS_TWO_THREAD_CHANGES
```

## 실행 조건

```text
image = tiagopeixoto/graph-tool@sha256:dce2c811ff1dcea8f796dd19ce36c885b8ac384a8d08691ea10ed49dc2d2dfd0
container = glim4-p-hbr-cl-env-smoke-v4
CPU = 1
OMP_NUM_THREADS = 1
OPENBLAS_NUM_THREADS = 1
memory = 2 GiB
network = none
GPU = none
natural data = none
hard wall = 240 seconds
output = D:\글림파일들\.hbr_cl_graph_tool_env_smoke_v4\glim4_p_hbr_cl_graph_tool_env_smoke_v4_results.json
```

정확히 한 번만 실행한다. PASS면 별도 natural 1M prereg만 열고, exit 139면 current graph-tool layered
경로를 폐쇄한다. 어느 경우에도 이 manifest에서 자연 1M이나 GPU로 넘어가지 않는다.

## 실행 후 판정

V4는 CPU/OpenMP 모두 1 thread로 정확히 한 번 실행됐지만 V3와 동일하게 native `exit 139`로 끝났다.
result JSON은 없고 output directory는 비어 있으며 container도 남지 않았다. 따라서 concurrency 가설은
기각하고 사전등록대로 current exact image의 layered fitter 경로를 폐쇄한다.
