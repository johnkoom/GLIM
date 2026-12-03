# GLIM3-680 Partial-Address Successor Ledger 사전설계

## 한 줄

몸통을 더 비틀지 않는다. 같은 D96 dense body 뒤 joint logits에, 학습에서 실제로 본
후속 글자만 꺼내는 고정 크기 부분주소 장부를 붙인다.

## 팔

- BASE: 공유 dense body만.
- TRUE: 최근 문맥을 초·중·종 부분주소 사다리로 조회.
- TOKEN: 같은 3단 사다리를 정확 token-ID 1/2/3-gram 주소로 조회.
- SHUFFLE: TRUE와 같은 구조지만 빈도대 보존 자모 배치를 조회.

모든 장부는 단계마다 같은 `65,536`개 `(주소, 후속, 횟수)` 슬롯만 보존한다.
값은 관측 후속 token-ID이고 hidden에는 넣지 않는다. Dirichlet 로그잔차를 body의
전체어휘 joint logits에 더한 뒤 한 번만 정규화한다.

## 데이터 계약

- 40M train pool, 1200 x 16 x 64의 body 학습 schedule에서 관측된 전이만 장부에 기록.
- calibration 128창에서 봉인 alpha grid 하나를 고르고, 분리 test 256창을 한 번 연다.
- 외부 pretrained model/weight/embedding/teacher 0.
- D96·4층 공유 body 하나라 팔별 학습 파라미터 차이는 0.

## 판정

- BASE-TRUE `>= +0.050`, paired 95% CI 하한 양수.
- TOKEN-TRUE `>= +0.015`, paired 95% CI 하한 양수.
- SHUFFLE-TRUE `>= +0.015`, paired 95% CI 하한 양수.
- 한 시드 전부 통과 때만 추가 두 시드.
- 실패 시 smoothing·slot·alpha 사촌 실험을 연타하지 않는다.

이는 634/148의 고정 종성 한 계단이 아니다. 세 문맥 길이에서 주소 해상도가 선택적으로
커지고, fixed-param body와 분리된 동일 슬롯 후속기억이라는 새 계열이다.
