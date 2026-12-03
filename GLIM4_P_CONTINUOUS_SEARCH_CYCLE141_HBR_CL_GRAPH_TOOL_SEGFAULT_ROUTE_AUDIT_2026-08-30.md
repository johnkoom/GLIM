# GLIM4-P 연속탐색 Cycle 141 — graph-tool segfault 경로 감사

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL`  
판정: `UPSTREAM_CRASH_FAMILY_FOUND__ONE_SINGLE_THREAD_DISCRIMINATOR_JUSTIFIED`

## 확인된 사실

V3는 `int64_t` map 변경 뒤 Python exception 없이 native `exit 139`로 끝났다. result JSON이 없어
정확한 crash 위치는 미확인이다.

공식 graph-tool GitLab에는 다음 동일 계열 보고가 있다.

- LayeredBlockState의 문서 예제 자체가 segmentation/double-free로 죽는 보고 #779:
  https://git.skewed.de/count0/graph-tool/-/issues/779
- multilevel minimization의 parallel path가 native crash하며 1 thread에서 동작했다는 보고 #809:
  https://git.skewed.de/count0/graph-tool/-/issues/809

두 보고는 다른 version/환경이므로 V3 원인을 확정하지 않는다. 다만 V3의 OpenMP 2 threads를 1로
줄이는 비교만이 algorithm, graph, type, image를 건드리지 않고 concurrency 가설을 반증하는 최소 검사다.

## 단일 판별

별도 V4는 V3에서 schema와 configured thread count만 바꾼다.

```text
V4 PASS:
  current image의 multi-thread path가 원인 후보가 됨; single-thread fitter로만 natural prereg 검토.

V4 exit 139:
  concurrency 가설 기각; current exact image의 layered route를 폐쇄.

V4 other failure:
  그 failure로 봉인; 자동 수정·다른 image 시도 없음.
```

V4는 CPU-only toy 한 번이며 자연자료와 GPU를 쓰지 않는다. 이는 성능 재시도가 아니라 crash 원인을
구분하는 마지막 environment discriminator다.
