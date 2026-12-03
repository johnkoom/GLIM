# GLIM3-665 Cross-Donor Jackknife Trust Bound 판정

## 결론

**FAIL / NON-PROMOTABLE — 방향 신호는 있으나 안전팔 누락과 사전 게이트 실패.**

- TRUE combined generic `4.67545`, ㅋ `4.08574`; 663 대비 `+0.00132/+0.01407 BPC`.
- generic TRUE 소유권 TOKEN/SHUFFLE `+0.05291/+0.07219`, CI95 양수.
- ㅋ TOKEN/SHUFFLE 우위 `+0.03078/+0.02706`, CI95 양수이나 SHUFFLE 크기 문턱 미달.
- 사전 개선 문턱 `+0.02`도 ㅋ `+0.01407`로 실패.
- 더 중요하게 ㅋ tune cold는 선택 정책이 global보다 `-0.16617 BPC` 나빴다. threshold
  후보에 always-global 안전팔이 없어 test 개선은 안정적 선택 결과로 볼 수 없다.

always-global을 넣으면 ㅋ tune은 663 정책으로 복귀하므로 GPU 재실행 없이 실패가
결정된다. 기존 test 문자는 더 이상 사용하지 않고, 완전히 새 문자 3-way 봉인으로
663 원리 자체를 한 번만 재검증한다.

코드 SHA256: `b3fba427f0778aeb65828fc07bd3903668eacdc26ed7ae371a9c24ca08edf820`.

