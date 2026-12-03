# GLIM4-01 Canonical Labeled-Address Phase Circuit 사전설계

독립 복제에서 공통-prefix 깊이 라우터는 장거리 이득을 재현했지만 TOKEN도 같은 깊이 통계를
학습해 margin이 무너졌다. 현재 회로는 “얼마나 비슷한가”만 남기고 **어떤 글림 모양 주소가
같았는가**를 버렸다.

새 주소는 자모 payload의 첫 3비트와 유효길이/연장 여부를 6비트 coarse label로 보존한다.
이는 초성의 기본 획, 중성의 방향, 종성의 존재·첫 획을 직접 나타낸다. 현재 앞 두 글자와
과거 문맥 사이에서 다음 7개 label 주소가 같은 전이만 최근 64글자에서 호출한다.

현재 초, 현재 중, 현재 종, 이전종+현재초, 이전중+현재중, 현재초+중, 현재중+종.

완전 codeword pair는 제외하고 값 전체가 order64 밖이며 현재 생성 prefix와 맞는 후속 bit만
센다. phase 공유 tree는 order64 logit, 봉인 near 128주소, 현재 coarse label 36비트, 7개
장거리 장부의 support·생존율·bit log-odds·거리 35값을 읽는다. 장거리 비교 바닥에는 현재
label까지 넣어, 먼 후속값의 추가 이득만 분리한다.

TRUE/SHUFFLE/TOKEN은 동일 label·phase·tree·조회 예산을 쓴다. 1M 통과선은 TRUE gain
`>=0.10 BPC`, far-over-near+label `>=0.01`, far 순열 CI95 양수, SHUFFLE/TOKEN margin
각각 `>=0.10`이다. 통과 전 규모 확대·4-02 승격은 금지한다.

