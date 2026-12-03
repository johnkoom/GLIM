# GLIM4-01 Hierarchical Component-Prefix Induction 사전설계

component equality 장부와 최장 categorical suffix 장부는 장거리 신호는 보였지만 TOKEN 대비
충분히 벌리지 못했다. 둘 다 `같다/다르다`만 보고, 글림 자모 내부의 획 순서와 모음 방향
prefix를 버린 것이 한계다.

새 주소는 자모 payload를 ID로 보지 않고 비트 경로로 읽는다. 최근 64글자의 과거 전이마다
현재 문맥과 공유하는 초·중·종 payload prefix를 앞에서부터 직접 세고, 다음 7개 family별
최장 prefix 후보만 남긴다.

1. 현재 초, 2. 현재 중, 3. 현재 종, 4. 이전종→현재초, 5. 현재 초+중,
6. 현재 중+종, 7. 이전중→현재중.

완전한 두 codeword 문맥은 제외하고 값 글자 전체가 order64 밖에 있으며 현재 생성 prefix와
맞을 때만 다음 raw bit 장부에 들어간다. 각 family는 최장 깊이·후보 수·bit log-odds·거리만
내므로 table 크기는 문맥 길이에 따라 늘지 않는다.

TRUE/SHUFFLE/TOKEN은 동일 64글자·7 family·조회/tree 예산을 쓴다. 1M 통과선은 TRUE gain
`>=0.10 BPC`, base-logit 재보정보다 `>=0.02`, test 주소 순열 CI95 양수, SHUFFLE/TOKEN
margin 각각 `>=0.10`이다. 통과 전 정수 회로·규모 확대·4-02 승격은 금지한다.

