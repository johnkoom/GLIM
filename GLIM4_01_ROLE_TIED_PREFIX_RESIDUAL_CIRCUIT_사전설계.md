# GLIM4-01 Role-Tied Prefix Residual Circuit 사전설계

63 phase 공유 회로는 TRUE gain `0.195933`, 장거리 인과 `0.220565`, SHUFFLE margin
`0.101565`를 넘었고 TOKEN margin만 `0.090304`였다. 남은 누출 자유도는 같은 자모 field의
비트 위치마다 별도 법칙을 둔 것이다.

새 판은 주소·데이터·tree를 바꾸지 않고 출력 법칙을 GLIM 문법의 8개 실제 역할로 더 강하게
묶는다: flag, 초 길이, 초 payload, 중 길이, 중 payload, 종 길이, 종 payload, special.
개별 branch와 payload 위치는 base logit에만 남고 장거리 구조 법칙은 역할 안에서 완전히
공유한다.

TRUE/SHUFFLE/TOKEN은 동일 8 role·tree·조회 예산을 쓴다. 1M 통과선은 TRUE gain
`>=0.10 BPC`, role-logit 재보정보다 `>=0.02`, 장거리 순열 CI95 양수, SHUFFLE/TOKEN
margin 각각 `>=0.10`이다. 통과 전 규모 확대·4-02 승격은 금지한다.

