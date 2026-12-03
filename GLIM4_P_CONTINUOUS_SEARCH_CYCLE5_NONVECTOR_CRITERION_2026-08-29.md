# GLIM4-P 연속 이론탐색 5차 — 무벡터 기준 교정

작성일: 2026-08-29  
상태: `CRITERION_CORRECTED__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
```

## 잘못된 기준

```text
수학적으로 vector와 동형이면 후보가 아니다.
```

이 기준은 사용할 수 없다. `M` bit의 모든 유한상태는 `2^M`개 상태의 one-hot vector로
표현할 수 있고, 모든 유한 전이함수도 그 one-hot 위 행렬/고차 tensor로 표현할 수 있다.
따라서 “vector로 표현 가능함”을 금지하면 Boolean circuit, DFA, stack의 bounded 판,
symbolic register까지 모든 유한 계산을 금지하게 된다.

사용자가 금지한 핵심도 단순한 배열 자료형이 아니다. GLIM bit가 embedding lookup 뒤에서
원인을 잃고, GLIM을 TOKEN으로 바꿔도 같은 predictor가 되는 구조다.

## 교정한 운용 기준

새 후보의 `무벡터/bit-native`는 다음 네 항을 동시에 뜻한다.

1. **No learned symbol embedding**: 문자/토큰 ID를 learned dense point로 치환하지 않는다.
2. **Literal lineage**: 각 GLIM choice bit가 내부의 명시적 literal/gate/operator로 남는다.
3. **Causal ownership**: frequency/length matched SHUFFLE과 TOKEN에서 그 연산의 이득이
   사라져야 한다.
4. **No hidden ledger**: 관계마다 row/slot/cache entry를 늘려 압축문제를 숨기지 않는다.

확률, scalar message, circuit node 배열은 자료형만으로 금지하지 않는다. 다만 그 값이
GLIM literal 경로와 연결되지 않은 dense semantic point가 되면 금지한다.

## 이 교정으로 다시 열리지 않는 것

- Boolean RNN: literal lineage는 가능하지만 natural finite quotient와 binding 증거가 없다.
- factor graph/PC: literal lineage는 가능하지만 exact bounded Compose와 selective relation
  Read를 함께 닫지 못했다.
- fast-weight/tensor memory: GLIM bit를 key/value projection으로 녹이고 rank/slot 용량문제가
  남는다.
- table/cache/sketch: direct bit encoding이어도 relation 정보량만큼 state가 늘어난다.
- GLIM operator algebra: literal lineage는 있지만 TOKEN/SHUFFLE 소유권이 자연판에서 없다.

즉 기준 교정은 과거 실패를 부활시키지 않는다. 다만 “모든 유한기계는 one-hot vector로
쓸 수 있다”는 공허한 이유로 새 discrete circuit를 기각하는 오류만 없앤다.

## 다음 후보가 가져야 할 새 불변량

```text
동일한 bounded circuit budget에서
canonical GLIM literal path가 반복되는 자연 예측관계를 회로 부분식으로 공유하여,
TRUE의 active subcircuit 수 또는 description length가 TOKEN/SHUFFLE보다 작고,
그 차이가 heldout next-choice NLL 감소로 이어져야 한다.
```

이는 정보가 공짜로 늘어난다는 주장이 아니다. canonical GLIM에서만 **회로 부분식 공유**가
실제로 일어나는지 묻는 제한모델 귀납편향 가설이다. 기존 reusable-law 감사의 작은
canonical 고유분 때문에 아직 후보가 아니라, 구조복잡도와 NLL을 같은 판에서 묶어야 하는
새 증거요구다.

## 현재 판정

```text
READY_FOR_APPROVAL = NO
NEW_SEARCH_AXIS = CAUSAL_LITERAL_SUBCIRCUIT_SHARING
ACTIVE_GOAL = CONTINUE
```

## 후속 로컬 대조

`GLIM4_02_REUSABLE_RELATION_LAW_MASS_POST_AUDIT_2026-08-28.md`가 이 축을 이미 자연자료에서
검사했다. 1M에서 relation lane 이득은 TRUE `0.026715`, SHUFFLE `0.024593
choice-BPC`였고 canonical 고유분은 `0.002122`뿐이었다. 전체 TRUE-SHUFFLE 문자 BPC
차이 `0.213112` 중 실제 predictor 차이는 `0.026300`, 나머지는 선택비트 수 차이였다.

따라서 Boolean 부분식 공유의 tree 수·깊이·MDL penalty를 다시 조정하지 않는다.

```text
CAUSAL_LITERAL_SUBCIRCUIT_SHARING = BLOCKED_REPEAT
REASON = NATURAL_CANONICAL_UNIQUE_MASS_TOO_SMALL
ACTIVE_GOAL = CONTINUE_TO_NEW_EVIDENCE_SOURCE
```

다음 주기는 최근 state-tracking 연구의 `deterministic state reveal`이 GLIM bitstream에서
semantic state의 학습신호로 실제 존재하는지 검사한다.
