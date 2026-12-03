# GLIM4-P/CBPD 단계별 사전등록

작성일: 2026-08-29  
상태: `EXECUTION_AUTHORIZED_2026-08-29__SEQUENTIAL_1M_10M_50M`

## 1. 단일 가설

```text
현재 문맥의 raw GLIM bit occurrence를 immutable proof leaf로 보존하고,
next-loss로 학습된 소수 causal relation rule이 만든 explicit hyperedge를 통해서만 읽으면,
anonymous recurrent state와 고정 semantic address 없이도
비-LIFO address-content 관계를 보존·선택·합성할 수 있다.
```

이 가설은 자연 BPC 우위를 전제하지 않는다. 합성 mechanism과 자연 적용량을 순서대로
통과해야만 50M 모델 후보가 된다.

## 2. 공통 금지

- 외부 pretrained model, embedding, parser, 형태소·구문·SRL label, teacher 금지.
- dense hidden/QKV, attention softmax, fast-weight matrix, SNN 이름 변경 금지.
- corpus context별 persistent row, suffix count, exact successor cache 금지.
- GLIM phase/jong/postfix를 gold semantic address로 선언 금지.
- 선택 위치만 점수내기 금지. 자연시험은 모든 next-character를 분모로 센다.
- gate 실패 뒤 rule 수·depth·window·threshold sweep 금지.

## 3. Gate 0 — 무학습 형식 self-test

GPU 없이 작은 hand graph에서 검사한다.

### 필수 검사

1. GLIM encode/decode roundtrip failure `0`.
2. input leaf multiset과 graph leaf multiset 불일치 `0`.
3. 두 partition 방식의 Compose graph가 node renaming 뒤 exact identical.
4. 같은 content를 가진 두 address binding의 graph collision `0`.
5. future leaf를 바꿔도 과거 score 변화 `0`.
6. illegal branch probability `0`, legal mass error `<=1e-9`.
7. 모든 nonlocal proof의 raw-leaf provenance coverage `1.0`.

하나라도 실패하면 `KILL_CBPD_FORMAL_MECHANISM`.

## 4. Gate 1 — collision-controlled 합성 CPU 시험

### 과제

- 임의 key `A`, 중간값 `B`, value `C`를 raw GLIM program으로 제시한다.
- 관계 `A->B`, `B->C`를 variable order와 variable distance에 둔다.
- query `A` 뒤에는 `C`의 합법 GLIM program을 예측한다.
- query 순서는 LIFO/FIFO가 아니며, 같은 content를 공유하는 decoy binding을 넣는다.
- train/test의 완성형 key/value 조합은 disjoint하게 한다.
- relation marker는 초중종/phase bit와 독립적으로 생성해 glyph-semantic shortcut을 막는다.

### 팔

1. `TRUE_CBPD`: full proof edge와 2-hop composition.
2. `NO_BIND`: child occurrence ID를 제거한 anonymous aggregation.
3. `EDGE_SHUFFLE`: edge 수·rule 수는 같고 endpoint만 sequence 안에서 섞는다.
4. `ONE_HOP`: 2-hop proof composition 제거.
5. `EXACT_TABLE_ORACLE`: 점수판일 뿐 CBPD 소유분에 포함하지 않는다.

### 통과문

- held-out full-value exact `>=0.98`.
- `TRUE - NO_BIND >=0.30` exact.
- `TRUE - EDGE_SHUFFLE >=0.30` exact.
- `TRUE - ONE_HOP >=0.20` exact.
- binding swap, edge deletion, leaf flip 각각 목표 proof를 바꾸는 causal rate `>=0.95`.
- unseen GLIM component combination exact `>=0.95`.
- provenance coverage `1.0`, collision `0`, finite, deterministic reload exact.

실패하면 `KILL_CBPD_BIND_OR_COMPOSE`; 자연자료로 가지 않는다.

## 5. Gate 2 — 자연 1M 적용량 감사

Gate 1 통과 뒤 실행한다. 사용자는 2026-08-29에 `1M -> 10M -> 50M` 순차 실행과
유휴 RTX 3060 Ti 사용을 승인했다. 앞 gate가 실패하면 뒤 규모는 열지 않는다.

### 고정 split

- frozen cache train의 앞 `1,000,000` characters.
- frozen cache val의 앞 `200,000` characters를 calibration으로 쓴다.
- frozen cache val의 다음 `200,000` characters를 untouched test로 쓴다.
- 각 split 시작에서 context를 초기화한다.
- 기존 frozen corpus/cache의 SHA와 실제 slice를 결과에 기록한다.

### 고정 예산

- context `128` characters.
- relation type 최대 `32`.
- rule template 최대 `2,048`.
- proof depth 최대 `3`.
- rule arity 최대 `3`.
- rule skeleton은 `Bind`, `Join`, `Predict` 세 종류만.
- guard literal은 raw bit-position/value, phase, boundary, relative-distance bucket만.
- literal include/exclude는 train-fold `NLL + MDL` 단일-toggle 감소로만 선택.
- full-code lexical exception rule 금지.
- rule 구조는 train에서만 고르고 calibration/test에서 frozen.

### 구현 잠금값

- local predictor는 직전 글자 raw leaf 8개와 두 칸 전 raw leaf 4개의 고정 12-bit
  signature를 쓴다. `slot x 4096` 고정 rule-weight bank이며 corpus별 새 row를 만들지 않는다.
- proof rule은 정확히 `32`개다. 각 rule은 raw leaf 3개의 query-anchor equality,
  middle occurrence raw leaf 2개의 고정 marker, 고정 `d1/d2`, `20..118` 범위 source
  distance를 갖는다. 전체-code equality, nearest/top-k 검색은 없다.
- 각 `(rule, output leaf slot)`은 최대 `2,048`개 Predict template다.
- 단일 template의 train-fold 후보는 source bit를 `0.05/0.95`로 읽고 local probability와
  `alpha=0.25`로 섞는다.
- template toggle은 train에서 `gain_bits > 16 + 0.5*log2(support)`이고
  `support >= 256`일 때만 포함한다. calibration/test 결과로 다시 고르지 않는다.
- 여러 proof가 겹치면 선택된 proof vote를 동일가중 평균한 뒤 같은 `alpha=0.25`로 local
  probability와 한 번만 섞는다.
- 모든 guard는 해당 occurrence에 실제 존재하는 raw leaf만 읽는다. fixed-frame padding은
  predicate나 payload로 쓰지 않는다.
- EDGE_SHUFFLE은 같은 source-distance bucket 안의 다른 과거 endpoint를 읽고, LEAF_FLIP은
  선택된 payload leaf 값만 반전한다.

### 비교팔

1. `CBPD_TRUE`.
2. `NO_PROOF`: 동일 local GLIM predictor와 output contract, proof graph만 제거.
3. `EDGE_SHUFFLE`: edge count/type/time-distance multiset 일치.
4. `LEAF_FLIP`: 예측에 쓰인 source leaf의 값만 matched flip.
5. `TOKEN_CODE`: 같은 code-length와 model budget의 prefix-free bijective control.

### 통과문

- `NO_PROOF_BPC - CBPD_TRUE_BPC >=0.05`.
- `EDGE_SHUFFLE_BPC - CBPD_TRUE_BPC >=0.03`.
- `LEAF_FLIP`이 TRUE proof gain의 `>=80%`를 제거.
- nonlocal proof 적용질량 `>=5%` of all next-character positions.
- proof 사용 위치의 conditional gain `>=0.10 BPC`.
- source distance median `>=16` characters, p90 `>=64`.
- rule 하나·문자 identity 하나가 전체 proof gain의 `20%`를 넘지 않음.
- TOKEN_CODE보다 나쁘더라도 일반 P mechanism은 살 수 있지만, canonical GLIM 소유권은
  주장하지 않는다. TRUE가 TOKEN보다 `>=0.03 BPC` 좋을 때만 GLIM-P ownership을 별도 기록한다.
- graph memory는 context 종료 뒤 `0`; persistent corpus rows `0`.
- finite, exact reload, split disjoint, legal mass error `<=1e-9`.

하나라도 핵심 세 문(`0.05`, `0.03`, `80%`)이 실패하면
`KILL_CBPD_NATURAL_FAMILY`; 튜닝하지 않는다.

## 6. Gate 3 — 10M 중간 규모

Gate 2의 핵심 세 문과 형식 gate가 모두 통과할 때만 연다.

- 같은 frozen cache의 train 앞 `10,000,000` characters만 사용한다.
- calibration/test, context, rule 언어, 비교팔, 고정 혼합식은 1M과 동일하다.
- 1M 결과를 보고 rule 수·mask·distance·threshold·혼합비를 바꾸지 않는다.
- 핵심 세 문 `0.05`, `0.03`, `80%`와 적용질량·거리·지배도 문을 모두 유지해야 한다.
- 하나라도 실패하면 `KILL_CBPD_10M`이며 50M은 금지한다.

## 7. Gate 4 — 50M 단일 GPU 후보

Gate 3 통과 때만 연다.

- 이름은 그때 `GLIM4_P_CBPD_50M_*`로 고정한다.
- 같은 frozen cache의 train 앞 `50,000,000` characters를 사용한다.
- 동일 corpus/split/context/legal output으로 matched Transformer와 비교한다.
- parameter 수, peak memory, train tokens/sec, inference chars/sec를 함께 낸다.
- 50M 통과: Transformer 대비 `>=0.02 BPC`, proof ownership 세 문 유지, 같은 장치 peak
  memory 초과 없음.
- 50M 실패면 100M/200M 금지.
- 50M 통과 시에만 100M, 100M 통과 시에만 200M을 각각 새 사전등록한다.

## 8. 성공·실패 해석

```text
Gate 1 PASS:
  explicit bit-proof graph가 binding과 composition을 수행한다.
  자연언어 성능 증거는 아니다.

Gate 2 PASS:
  자연 next-loss에서 shared proof rule의 적용량과 인과사용이 있다.
  Transformer 승리 증거는 아니다.

Gate 3 PASS:
  10M에서도 1M의 proof ownership이 유지된다.
  Transformer 승리 증거는 아니다.

Gate 4 PASS:
  50M 동일조건에서만 Transformer보다 낫다.
  100M/200M과 속도·전력은 별도다.
```

## 9. 실행 승인 경계

2026-08-29 사용자 지시 `그럼 1 10 50까지만 해보고 장단점 보고해줘`, 이어진
`TI로 돌려 지금 쉬고 있으니까`를 이번 순차 실행의 승인으로 기록한다. 물리 GPU 1번
RTX 3060 Ti만 쓴다. Gate 0/1 -> 1M -> 10M -> 50M 순서를 지키고, 첫 실패에서 멈춘다.
