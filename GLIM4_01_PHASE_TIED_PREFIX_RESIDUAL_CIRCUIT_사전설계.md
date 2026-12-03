# GLIM4-01 Phase-Tied Prefix Residual Circuit 사전설계

HCPI의 장거리 자모-prefix 신호는 TRUE에서 강했지만 grammar node마다 별도 tree를 주자 TOKEN도
임의 code branch를 따로 외워 margin이 줄었다. canonical GLIM의 조합 이점을 살리려면 출력
법칙을 문자 branch가 아니라 **초·중·종 비트 단계**끼리 공유해야 한다.

새 회로는 order64를 그대로 바닥으로 두고, HCPI의 7 family × 5 장거리 장부를 읽는 residual
tree를 grammar node 대신 다음 63개 실행 phase에 묶는다.

- flag 1, 초 길이 5, 초 payload 16, 중 길이 4, 중 payload 10,
  종 길이 5, 종 payload 18, special payload 4.
- 같은 phase의 모든 합법 code branch가 하나의 법칙을 공유한다.
- 완전 두 codeword 문맥 제외, source는 order64 밖, 현재 prefix 합법성 계약은 유지한다.

TRUE/SHUFFLE/TOKEN은 동일 phase·tree·조회 예산을 쓴다. test에서는 장거리 장부만 phase 안에서
순열한다. 1M 통과선은 TRUE gain `>=0.10 BPC`, phase-logit 재보정보다 `>=0.02`, 순열 CI95
양수, SHUFFLE/TOKEN margin 각각 `>=0.10`이다. 통과 전 규모 확대·4-02 승격은 금지한다.

