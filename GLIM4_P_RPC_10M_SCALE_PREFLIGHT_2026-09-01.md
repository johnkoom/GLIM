# GLIM4-P/RPC 10M 스케일 사전검사

날짜: 2026-09-01  
판정: `READY__PACKED_EXACT_RELATION_BUILDER_REQUIRED_BEFORE_10M_FULL_LOOP`

## GOAL 잠금

```text
최종 완료:
  1M 양성을 보존한 동일 RPC를 10M·50M·100M에서 검증하고,
  matched TRUE/SHUFFLE/TOKEN과 동일 장비 Transformer 비교까지 모두 실제 산출물로 증명한다.
현재 병목:
  1M 관계장부 생성기는 Python Counter를 direct와 2·3·5분할에 여러 벌 만들어 10M 메모리 확장이 나쁘다.
이번 직접 진전:
  논리 관계와 확률을 바꾸지 않고 packed 정수 배열 한 거리씩만 세는 exact compiler를 만든다.
금지:
  DCL V2/HCTW 재실행, RFL codec 수리, 새 데이터, 외부 모델, GPU 사용, 결과 후 문턱 변경.
```

## 10M 실제 입력

- train symbol: `10,000,000`
- train SHA-256: `55f52571d442c9e2bd61087e12e4a982613a1decc906d9a619cac493e3b7a0c7`
- `<unk>` symbol: `112`
- 길이 16 이하 한글 단어 vocabulary: `361,465`
- 한글 word event: `2,429,645`
- canonical bit event: `204,455,812`
- 측정 당시 사용 가능 RAM: `2,013,057,024 B`
- D: 여유: `82,452,475,904 B`
- character roundtrip failure: `0`

## 기존 방식 그대로 확대가 아닌 이유

기존 relation builder는 전체 relation Counter를 만든 뒤, Compose 검사용 2·3·5분할 Counter도 다시 만든다.
1M의 전체 프로세스 peak는 이미 `639,967,232 B`였다. 10M 관계사건을 같은 Python 객체 구조로 여러 벌
동시에 두는 것은 1.25 GiB 아래라고 보장할 수 없다.

이 문제는 DCL V2/HCTW의 bit-table Writer를 고치는 일이 아니다. 두 봉인 코드는 재실행하지 않는다.
이번 변경은 RPC의 generic word-relation CSR 생성기만 exact packed array로 교체한다.

## 고정 packed 불변량

1. word event는 `int32` 한 배열에 기록한다.
2. d1과 d2를 동시에 만들지 않고 한 거리씩 계산한다.
3. edge는 `(source << 32) | target`의 `uint64` 한 값으로 저장한다.
4. 같은 key는 `numpy.unique`로 정수 count를 정확히 합친다.
5. RESET은 관계를 끊고, OOV는 위치는 보존하되 endpoint 관계에는 쓰지 않는다.
6. 2·3·5분할은 각 target 구간에 필요한 왼쪽 1·2 event만 넘겨 direct 결과와 exact 비교한다.
7. 최종 CSR의 target/count/offset과 원래 1M builder 결과가 smoke에서 byte-exact해야 한다.

따라서 논리적으로 다음이 유지돼야 한다.

```text
PackedBuild(events) = OriginalCounterBuild(events)
PackedCompose_2_3_5(events) = PackedBuild(events)
```

## smoke 문턱

- frozen train 첫 `100,000` symbol
- original Counter builder와 packed builder의 vocabulary·word order·unigram·d1·d2 배열 전부 byte-exact
- direct 대 2·3·5분할 count exact
- roundtrip failure `0`
- peak working set `536,870,912 B` 이하
- GPU `0`

하나라도 실패하면 10M full-loop를 만들지 않는다.

## 10M 고정 선택

- relation: packed exact builder, train 첫 10M
- validation: 기존 frozen `val[-200,000:]`
- Read weight: 1M에서 고정한 `a=0.47653364701522943`, `b=0.11786825462602575`
- 이유: 큰 규모 결과를 보고 scalar를 다시 맞추지 않고 동일 알고리즘 기울기를 측정한다.
- TRUE fallback table: `2^25` slot, 8 CPU thread
- relation·fallback·score는 단계별로 메모리에서 해제한다.
- relation delta가 양수이고 correctness가 통과한 뒤에만 10M matched 대조군을 실행한다.

## 10M 중단선

- 입력 SHA 불일치
- packed smoke 불일치
- peak working set `1,610,612,736 B` 초과
- 전체 산출물 `1,073,741,824 B` 초과
- TRUE full-loop wall time `10,800 s` 초과
- 확률합·경로 오차 `1e-10` 초과
- 200,000개 미점수 또는 합계 오차 `1e-9 bits` 초과
- relation delta `<=0`이면 matched 대조는 열지 않고 10M 관계축을 국소 음성으로 기록

## 다음 산출물

- `GLIM4_P_RPC_PACKED_RELATION_BUILDER.py`
- `GLIM4_P_RPC_PACKED_RELATION_BUILDER_SMOKE_RESULT_20260901.json`
- smoke가 통과한 경우에만 `GLIM4_P_RPC_NATURAL_10M_FULL_LOOP.py`와 10M 산출물
