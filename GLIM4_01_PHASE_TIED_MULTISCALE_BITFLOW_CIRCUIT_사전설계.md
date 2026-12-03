# GLIM4-01 Phase-Tied Multiscale Bitflow Circuit 사전설계

63 phase 공유 장거리 회로는 TRUE를 order64보다 `0.195933 BPC` 개선했고 TOKEN margin이
`0.090304`까지 왔다. 별도 인과 감사에서는 경계정렬 근거리 raw GLIM bit도 실제 잔차를
줄였다. 두 신호를 grammar node별로 합쳤을 때는 경쟁했지만, phase 공유 회로에서는 같은
초·중·종 실행 위치의 법칙으로 정렬되므로 상보 가능성이 남는다.

새 회로는 한 phase tree가 다음을 공동으로 읽는다.

1. order64 base logit.
2. 봉인된 최근 8글자의 경계정렬 raw GLIM 주소 128개.
3. order64 밖 최근 64글자의 계층형 자모-prefix induction 주소 35개.

TRUE가 고른 근거리 열은 SHUFFLE/TOKEN에도 그대로 고정한다. 비교는 같은 phase 공유
`base+near` 회로이며 test에서는 3번 장거리 열만 phase 안에서 순열한다.

1M 통과선은 TRUE gain `>=0.10 BPC`, 장거리가 near-only보다 `>=0.01`, 장거리 순열 CI95
양수, SHUFFLE/TOKEN margin 각각 `>=0.10`이다. 통과해도 정수/Boolean 재구현 전에는
규모 확대나 4-02 승격을 금지한다.

