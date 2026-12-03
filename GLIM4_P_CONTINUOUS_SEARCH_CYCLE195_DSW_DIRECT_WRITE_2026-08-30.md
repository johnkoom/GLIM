# GLIM4-P 연속탐색 Cycle 195 — DSW direct exact Write

날짜: 2026-08-30  
판정: `DIRECT_SORTED_WRITE_PASS_1M__DENSE_HASH_DROP_REMOVED`

TRUE 1M의 2,053만 long 사건을 직접 sort/run-aggregate해 기존 hash drop 2,553건을 정확히
회수했다. drop 0, event conservation, short/global exact, 기존 live component non-decrease가 모두
통과했고 SDTL+prefix18까지 전수 exact였다.

이제 storage/read뿐 아니라 Write도 같은 rolling-bit 사건을 사용한다. argsort 메모리는 다음
split-rail in-place sort로 제거한다. 예측함수 자체의 새 residual law는 아직 아니다.
