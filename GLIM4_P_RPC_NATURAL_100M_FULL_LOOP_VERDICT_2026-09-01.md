# GLIM4-P/RPC 자연 100M full-loop 판정

날짜: 2026-09-01  
판정: `FATAL_IMPLEMENTATION`

## 결과

- U BPC: `4.238563725545288`
- D1+D2 BPC: `3.9008298683106393`
- relation 개선: `0.33773385723464866`
- OOV BPC: `12.48974659681872`
- 실패 검사: `['sampled_generation_legal']`
- 최대 메모리: `3077931008` B
- 산출물: `2581972434` B
- 총 시간: `33724.77787769999` s
- GPU: `0`

## 다음

relation 개선이 양수이고 correctness가 통과한 경우에만 100M matched GLIM 고유성 검사를 연다.
100M 통과도 동일 조건 Transformer 비교 전에는 전체 목표 완료가 아니다.

결과 SHA-256: `439ff8056bbe42f08f4af55b92e7c268b326b26097ede1aab11a021ddd4a1774`
