# GLIM4-P/HBR-CL graph-tool 환경 smoke 판정

판정: `BLOCKED_GRAPH_TOOL_VERSION__ONE_RUN_SEALED`

## 확인된 사실

- Docker client/server: `29.6.1 / 29.6.1`
- image: `tiagopeixoto/graph-tool:release-3.1`
- RepoDigest: `sha256:dce2c811ff1dcea8f796dd19ce36c885b8ac384a8d08691ea10ed49dc2d2dfd0`
- 실행 횟수: CPU-only container 1회
- 실제 graph-tool: `3.2dev (commit a47274af, Fri Jul 17 16:10:20 2026 +0300)`
- openmp: enabled, threads `2`
- container network: `lo`만 존재
- GPU visible: `false`
- natural files opened: `0`
- elapsed: `0.002891442s`
- container: `--rm` 뒤 잔존 없음

## 차단 원인

image tag와 digest는 사전등록값과 일치했지만 image 내부 버전은 `3.1*`이 아니라 `3.2dev*`였다.
따라서 사전등록한 첫 version gate에서 정상 차단됐다. fitter 두 번 실행, partition 안정성,
description length, edge-ratio parity는 검사되지 않았다.

이는 HBR-CL 실패도 fitter 성공도 아니다. 현재 확인된 것은 선택한 image가 고정 environment 계약과
불일치한다는 것뿐이다. version gate 완화나 다른 image 사용은 새 route audit과 별도 승인 전 금지한다.

## 무결성

```text
code SHA-256:
  2b3547bc115c4661bc483af368756fa87238c91cac140ef5f2aa0eec7f9b1576
result SHA-256:
  1f6b04eb3bf40d0ad82a8116419209b921350e80ff7a4d3df6b42d4203fe2644
result:
  D:\글림파일들\.hbr_cl_graph_tool_env_smoke\glim4_p_hbr_cl_graph_tool_env_smoke_results.json
```
