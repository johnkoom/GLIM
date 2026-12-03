# GLIM4-01 예측 논리상태 계보 감사

작성일: 2026-08-26  
판정: `REJECT_BEFORE_EXPERIMENT_DUPLICATE_AND_NO_010_LOWER_BOUND`

## 검토 후보

고정 `K`비트 상태를 두고, 이전 상태와 현재 GLIM의 `(phase, bit)`로 각 상태비트를
희소 Boolean 규칙으로 갱신한다. 규칙은 gradient/STE가 아니라 정수 마스크와
heldout MDL로 고르고, 상태에서 합법 GLIM 출력만 예측한다는 후보를 검토했다.

## 수학적 환원

`K`비트 상태와 결정적 갱신식은 최대 `2^K`상태의 결정적 유한상태기계다.
Boolean 회로 표기는 전이표의 압축 가능성은 만들지만 새로운 예측상태 종류를
만들지는 않는다. 따라서 새 주장이 되려면 다음 둘을 동시에 증명해야 한다.

1. 자연 한국어에서 필요한 GLIM 구조 전이가 작은 Boolean 회로로 압축된다.
2. 같은 계산·저장량의 TOKEN/빈도대 SHUFFLE 회로에는 그 압축이 불가능하다.

현재 후보에는 이 두 항의 자연 heldout 하한이 없다.

## 기존 계보와의 중복

- `GLIM3_214D_BOOLEAN_LAW_QUOTIENT.py`: Boolean 법칙 후보소거.
- `GLIM3_214E_PREDICTIVE_QUOTIENT_REFINEMENT.py` 및
  `GLIM3_214G_NOVEL_PREDICTIVE_STATE_BIRTH.py`: 미래동치 상태 분할·탄생.
- `GLIM3_219A_BIT_SERIAL_CAUSAL_QUOTIENT.py`: `(state, phase, bit)` 결정 전이와
  미래분포 기반 분할·합침, phase별 다음비트 방출을 이미 직접 구현.
- `GLIM3_06_COLAB.py`: GLIM 비트 기반 Boolean CA 재귀상태.
- `GLIM4_01_TO_02_BOOLEAN_STATE_GATE.py`: binary MUX recurrence를 STE로 학습.
- `GLIM4_01_BITFLOW_RULE_LEARNING_GATE.py`: 정수 clause mask로 COPY/XOR 규칙 학습.
- `GLIM4_01_PREDICTIVE_QUOTIENT_BIT_AUTOMATON_AUDIT.py`: 자연문 word-path
  예측동치상태와 TRUE/SHUFFLE/TOKEN 비교.

따라서 이 후보는 위 계보의 빈 칸을 채우는 새 정보원이 아니라,
`214/219의 상태기계 + 4-01의 clause learner` 결합이다.

## 직접 증거

### 219A

저장 결과는 `NOT_TESTED_CONTROL`이다. 학습기가 `K=1`에 머물러 상태목적지
Sattolo 대조를 만들 수 없었다. 성능 실패로 확정할 수는 없지만 자연 데이터에서
두 번째 예측상태가 태어났다는 증거도 없다.

### 4-01 Boolean recurrence

COPY32, XOR7_31, PREFIX_PARITY가 모두 약 50% 정확도였다. STE 경로의 실패이므로
정수 규칙학습 전체를 반증하지는 않지만 재귀상태 학습 성공 증거는 아니다.

### 4-01 정적 clause learner

고정 32비트 창의 COPY/XOR는 배웠다. 그러나 상태가 없는 정적 창이며,
GLIM_GRAMMAR 이득 `0.06615 bit/bit`는 합법 코드 문법을 배운 결과라 합법 글몸으로
정규화한 언어 BPC 이득의 하한이 아니다.

### 4-01 predictive quotient bit automaton

TRUE에서 local prefix 대비 quotient 연결은 `-0.028605 BPC`, 두 번째 상태는
한 상태보다 `-0.003192 BPC`, test state coverage는 `0.3695`였다. 즉 자연 연결을
예측동치상태로 압축한다는 직접 판은 악화했다.

## 전체 실패사와 합친 판정

`707~713` 종합의 핵심은 full GLIM 주소가 닫힌 어휘에서 token ID와 전단사이고,
새 이득은 부분주소 공유·미관측 조립·계산비 절약에서만 생긴다는 것이다.
예측 논리상태 후보는 현재 이 셋의 자연 적용질량을 넓히지 못한다.

기존 자연 GLIM 소유권의 강한 수치도 `TRDG +0.07402 BPC`, `GRDC +0.03208 BPC`,
QOR 종성유무 `+0.00487 BPC` 수준이며 서로 독립이라는 증거가 없어 합산할 수 없다.
따라서 등록식

```text
보수적 전체 이득 하한 = 적용질량 * matched-control 사건당 이득 + 계산비 재투자
```

에서 `+0.10 BPC`를 보장하지 못한다.

## 결정

- 새 실험 번호를 열지 않는다.
- Boolean 상태비트 수, clause 수, state 수, 미래길이를 바꾸는 실험은 금지한다.
- 다음 후보는 구현 전에 아래 증거를 내야 한다.
  1. `214/219/4-01`로 환원되지 않는 새 상태변수.
  2. TRUE에만 작은 회로가 존재한다는 구조복잡도 분리.
  3. train-only 적용질량과 heldout matched-control 이득으로 계산한 `>=0.10 BPC` 하한.

이 세 항이 없으면 실험은 연구가 아니라 번호판 도색이다.
