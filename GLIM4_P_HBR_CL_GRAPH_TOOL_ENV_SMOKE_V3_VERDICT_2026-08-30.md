# GLIM4-P HBR-CL graph-tool environment smoke V3 판정

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
판정: `BLOCKED_NATIVE_SEGFAULT_EXIT139__ONE_RUN_SEALED`

## 실행 사실

```text
image = tiagopeixoto/graph-tool@sha256:dce2c811ff1dcea8f796dd19ce36c885b8ac384a8d08691ea10ed49dc2d2dfd0
runtime pin = 3.2dev (commit a47274af, Fri Jul 17 16:10:20 2026 +0300)
code_sha256 = 9768388659DCCD44ED75956D070E2F0715E0ABD13EF4EC5236A608A29FB6492A
CPU = 2
memory_limit = 2 GiB
network = off
GPU = off
process_exit = 139
result_json = absent
remaining_container = none
```

V3는 정확히 한 번 실행됐다. stderr에는 read-only home 때문에 Matplotlib cache를 `/tmp`에 만들었다는
경고만 있었고 Python exception이나 gate result는 출력되지 않았다. process는 native segmentation
fault를 뜻하는 exit 139로 끝나 atomic result JSON을 만들지 못했다.

## 판정 경계

`int64_t` 변경으로 V2의 Python binding `ValueError`가 반복됐다는 증거는 없지만, JSON이 없으므로 어느
gate까지 통과했는지 확정할 수 없다. 따라서 fitter PASS도 HBR-CL 반례도 아니며 성능 수치는 0개다.

V3 code와 빈 output directory, 이 verdict를 봉인한다. V3 재실행, 즉석 instrumentation, 다른 image,
자연 1M, GPU 이식은 새 원인 감사 전까지 금지한다.
