# GLIM4-P 연속탐색 Cycle 140 — HBR-CL graph-tool environment smoke V3 manifest

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
판정: `BLOCKED_NATIVE_SEGFAULT_EXIT139__ONE_RUN_SEALED`

```text
ALGORITHM_AUTHORITY = CYCLE132_UNCHANGED
ALGEBRA_TOY = CYCLE134_PASS
V1 = SEALED_VERSION_GATE_BLOCK
V2 = SEALED_PROPERTY_TYPE_BLOCK
ROOT_CAUSE = CYCLE139_CONFIRMED
NATURAL_DATA = FORBIDDEN
GPU = FORBIDDEN
```

## 유일한 code 차이

V2를 수정하지 않고 별도 V3를 만든다. 허용 차이는 다음 넷뿐이다.

```text
schema: V2 -> V3
node_type property: int -> int64_t
context type_map property: int -> int64_t
context block_map property: int -> int64_t
```

그 밖의 graph, seed `4_129_001`, fit 2회, 수식, 100 edge-ratio cases, gate와 자원은 V2와 같다.

```text
V3_CODE_SHA256 = 9768388659DCCD44ED75956D070E2F0715E0ABD13EF4EC5236A608A29FB6492A
V2_TO_V3_DIFF = EXACTLY_SCHEMA_PLUS_THREE_INT64_MAP_CHANGES
```

## 고정 실행

```text
image = tiagopeixoto/graph-tool@sha256:dce2c811ff1dcea8f796dd19ce36c885b8ac384a8d08691ea10ed49dc2d2dfd0
runtime = 3.2dev (commit a47274af, Fri Jul 17 16:10:20 2026 +0300)
container = glim4-p-hbr-cl-env-smoke-v3
CPU = 2
memory = 2 GiB
pids = 256
network = none
GPU = none
source mount = read-only
output = D:\글림파일들\.hbr_cl_graph_tool_env_smoke_v3\glim4_p_hbr_cl_graph_tool_env_smoke_v3_results.json
hard wall = 240 seconds
```

## 성공 gate

V2의 고정 gate를 그대로 쓴다. 두 fit의 canonical bottom partition과 description length가 같고,
node-type block 교차가 0이며 independent 2-layer 모델이고, 100개 closed-form/`modify_edge_dS`
절대오차가 `1e-10` 이하여야 한다.

모두 통과하면 `PASS_GRAPH_TOOL_ENV__READY_FOR_SEPARATE_NATURAL_1M_PREREG`다. 실패하면 V3도 봉인하고
결과 뒤 수정·재실행하지 않는다. 사용자의 현재 thread 진행 지시를 이 정확한 CPU 단발 범위에 적용한다.

## 실행 후 판정

V3를 exact 조건으로 한 번 실행했으나 native process가 `exit 139`로 종료했다. Python exception이나
result JSON은 없고 output directory는 비어 있으며 `--rm` 뒤 container도 남지 않았다. stderr의 유일한
문자는 Matplotlib가 read-only home 대신 `/tmp` cache를 사용했다는 경고였다.

정확한 crash 위치와 fit 진입 여부는 미확인이다. V3는 봉인하며 새 원인 감사 전에는 재실행하지 않는다.
