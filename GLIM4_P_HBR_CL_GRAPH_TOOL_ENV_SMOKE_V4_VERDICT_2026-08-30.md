# GLIM4-P HBR-CL graph-tool environment smoke V4 판정

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
판정: `BLOCKED_SINGLE_THREAD_SEGFAULT__CURRENT_LAYERED_ROUTE_CLOSED`

## 실행 사실

```text
image = tiagopeixoto/graph-tool@sha256:dce2c811ff1dcea8f796dd19ce36c885b8ac384a8d08691ea10ed49dc2d2dfd0
code_sha256 = BE385818480E0F3B0EFE31E42A818AFFB2BA4E9D9E5EFEEBF51388426ED0F10E
CPU = 1
OMP_NUM_THREADS = 1
OPENBLAS_NUM_THREADS = 1
memory_limit = 2 GiB
network = off
GPU = off
process_exit = 139
result_json = absent
output_directory_items = 0
remaining_container = none
```

V4는 사전등록대로 정확히 한 번 실행됐고 V3와 같은 native exit 139로 끝났다. Python exception이나
result JSON은 없었다. 따라서 multi-thread 원인 가설은 기각된다.

## 경로 판정

current exact image에서 HBR-CL의 `LayeredBlockState` fitter 경로는 검증 불가능 상태다. 알고리즘 반례는
아니지만 실행 기반도 없다. V4를 봉인하고 이 image에서 V5, thread 변경, 즉석 instrumentation을 하지
않는다. 다른 version/image도 동일 후보의 자동 retry로 열지 않는다.

다음 연구는 실패한 binary를 계속 바꾸는 것이 아니라, HBR의 독립관계·shared partition 목적을 보존하는
다른 명시적 fitter 또는 새 후보를 먼저 수학적으로 정의해야 한다. 자연 1M과 GPU 이식은 아직 금지다.
