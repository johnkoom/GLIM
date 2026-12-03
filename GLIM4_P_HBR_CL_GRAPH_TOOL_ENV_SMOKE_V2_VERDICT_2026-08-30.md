# GLIM4-P HBR-CL graph-tool environment smoke V2 판정

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
판정: `BLOCKED_PCLABEL_PROPERTY_TYPE__ONE_RUN_SEALED`

## 실행 사실

```text
image = tiagopeixoto/graph-tool@sha256:dce2c811ff1dcea8f796dd19ce36c885b8ac384a8d08691ea10ed49dc2d2dfd0
runtime = 3.2dev (commit a47274af, Fri Jul 17 16:10:20 2026 +0300)
seed = 4129001
CPU = 2
memory_limit = 2 GiB
network = off
GPU = off
natural_files_opened = 0
code_sha256 = f7f598a9fe77b1ef67718f0e262869fdae0ab48f521a3c1528aa92cb188ea66f
result_sha256 = b5672e684568084afd456385481429e2ab236d6c4bd5f17feeae70201b26b549
elapsed_seconds = 0.06531517400003395
peak_rss_bytes = 296157184
```

V2 container는 정확히 한 번 실행했고 `--rm` 뒤 잔존 container가 없다. exact digest/version,
OpenMP 2 threads, network/GPU/natural-data 관문은 통과했다.

## 차단 원인

첫 `LayeredBlockState` 생성 중 `pclabel`로 전달한 `int32_t` vertex property가 binding이 요구한
`long` property와 맞지 않아 종료했다.

```text
ValueError: Cannot extract parameter "clabel" of desired types
["boost::checked_vector_property_map<long, ...>"]
from ... value type 'int32_t'
```

따라서 partition fit은 0회이고 partition 안정성, description length, edge-ratio 관문은 미실행이다.
이 결과는 HBR-CL 수식이나 fitter 성능의 반례가 아니라 smoke harness의 property-type 호환 실패다.

## 봉인

V2 code/result/verdict는 수정하거나 재실행하지 않는다. 다음 실행은 공식 graph-tool 자료로 요구 type을
확인하고, 변경 지점을 사전등록한 별도 V3에서만 허용한다. 자연 1M과 GPU는 계속 금지한다.
