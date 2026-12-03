# GLIM4-01 Fragment Co-occurrence Graph 사전설계

부분주소로 과거 후속을 복사한 두 판은 일반 induction 이득만 남고 GLIM 소유권을
실패했다. 이번 판은 비트 모양 유사도를 사용하지 않는다. 최근 64글자에 실제로 나타난
GLIM 초·중·종 조각과 다음 GLIM 실행어의 동시출현 빈도를 희소 그래프 간선으로 학습한다.

## 그래프

- source node: 초, 중, 종, 초+중, 중+종의 부분 GLIM 주소. 완전 글자 주소는 금지한다.
- distance lane: 1~2, 3~8, 9~24, 25~64글자 전의 네 구간.
- edge value: 해당 source가 문맥에 있을 때 관측된 다음 GLIM code/length의 정수 횟수.
- router: 20개 source-family lane과 exact bigram 바닥의 calibration-only EM 신뢰도.
- token ID는 배열 위치로만 쓰며 source 표현·유사도·학습 몸통으로 쓰지 않는다.

TRUE, 빈도대 SHUFFLE, 전역 TOKEN에 동일 노드 수·거리 lane·간선 배열·학습 자유도를 준다.
100K test에서 bigram 대비 `>=0.15 BPC`, TRUE가 SHUFFLE과 TOKEN보다 각각 `>=0.05 BPC`,
모든 CI95 양수일 때만 규모를 늘린다. 실패하면 orderless fragment graph를 닫는다.
