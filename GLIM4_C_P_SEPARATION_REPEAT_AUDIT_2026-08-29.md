# GLIM4-C / GLIM4-P 분리 방향 반복감사

작성일: 2026-08-29  
판정:

```text
PROJECT_BOUNDARY = ADOPT
NEW_TRANSFORMER_WIN_EXPERIMENT = BLOCKED_REPEAT
GLIM_P_NEW_ALGORITHM = BLOCKED_NO_MECHANISM
CODE = NOT_RUN
GPU = NOT_RUN
```

## 1. 이번 승인 범위

```text
목표:
  GLIM-C(실행·조립 compiler)와 GLIM-P(일반 예측기관)를 분리한다.

반드시 지킬 것:
  GLIM-C와 GLIM-P의 상태·시간축·성능 소유권을 분리한다.
  GLIM-C가 corpus와 함께 커지는 관계 장부를 갖지 않게 한다.
  과거 성공 원인과 근본 구조·형식·공학 감사를 함께 반영한다.

하면 안 되는 것:
  CEPS와 program-head 압축을 새 이름으로 재실행하지 않는다.
  compiler 성공을 의미기관·Transformer 승리로 확대하지 않는다.
  새 상태 불변량 없이 GLIM-P 코드나 GPU 실험을 열지 않는다.

이번에 허가된 범위:
  기존 증거 대조와 C/P 경계 설계 문서화만 한다.
```

## 2. 중복 판정

이번 방향은 새 알고리즘이 아니다. 아래 기존 계약이 이미 같은 층 분리를 명시했다.

- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
  - program layer: prefix-free grammar, forced transition 실행, 합법 확률질량 보장
  - predictive-state layer: 문맥 상태와 다음 선택 확률 담당
  - GLIM 합법성 이득과 범용 문맥 이득의 소유권 분리
- `GLIM4_01_CEPS_ONE_EXPERIMENT_*`
  - 실제 choice-event predictor로 한 번 구현·학습·실측
- `GLIM4_01_PROGRAM_LOGIT_COMPRESSIBILITY_ORACLE_*`
  - persistent state를 동결하고 stateless program decoder를 두는 수리 경로까지 사전 반증

따라서 `GLIM-C/P`라는 이름만으로 CEPS 계열을 다시 열면 `BLOCKED_REPEAT`다.

## 3. 이미 확인된 결과

### 3.1 CEPS

| 항목 | 결과 | 의미 |
|---|---:|---|
| TRUE BPC | 4.517979 | 기준 후보 |
| SHUFFLE BPC | 4.579603 | TRUE가 0.061624 우세 |
| FLAT_FULL BPC | 4.346697 | TRUE가 0.171282 열세 |
| GLIM4-01 order64 10M | 4.096600 | TRUE가 0.421379 열세 |
| parameter bytes / FLAT | 6.94% | 저장 행 수 감소 |
| 분석 MAC / FLAT | 0.9189x | MAC만 소폭 감소 |
| 같은 3060 Ti latency / FLAT | 2.3207x | 실제로 더 느림 |
| 평균 choice/character | 12.7995 | 직렬 실행 병목 |

확인된 원인은 세 가지다.

1. canonical program 신호는 실제지만 lexical 자유도 손실보다 작았다.
2. 문법 right-language가 같아도 다음문자 예측분포는 같지 않았다.
3. persistent 문맥시계와 한 글자 내부 program 시계를 섞어 장거리 상태를 낭비했다.

### 3.2 수리 경로 oracle

문맥 상태는 문자당 한 번만 갱신하고 GLIM program decoder는 상태를 동결하는 경로도 이미
oracle로 검사됐다.

| 항목 | 결과 | 판정 |
|---|---:|---|
| FULL head | 4.346697 BPC | 기준 |
| TRUE top-1024 | 5.543355 BPC | +1.196659, 실패 |
| SHUFFLE top-1024 | 5.484368 BPC | TRUE보다 0.058987 우세 |
| retained parameter | 9.164% | 크기만 통과 |

즉 canonical GLIM tree는 learned lexical probability를 SHUFFLE보다 희소하게 압축하지
못했다. `slow GLIM-P + frozen GLIM-C decoder`를 closed-vocabulary head 대체기로 다시
실험하는 것도 닫혔다.

## 4. 거대 장부와의 경계

### 거대 장부

- corpus의 context, suffix, 관계, 예외를 행으로 계속 추가한다.
- 상태·checkpoint가 관측량 또는 고유 관계 수에 따라 자란다.
- 정확 조회를 일반화된 의미상태로 오인한다.

### 허용되는 GLIM-C

- canonical program의 가역 encode/decode를 수행한다.
- 고정 prefix-free grammar와 합법어 집합을 실행한다.
- forced transition과 legal normalization을 정확히 처리한다.
- 미관측 글자의 부분자모 조립·fallback을 제공한다.
- corpus 관계, suffix, 문장 주소, 예외행을 저장하지 않는다.
- C의 영속 크기는 corpus 길이와 독립이어야 한다.

### GLIM-P

- 학습되는 일반 문맥관계와 prediction credit를 담당한다.
- C 내부 choice 수 때문에 persistent state를 여러 번 갱신하지 않는다.
- 상태가 raw history를 그대로 누적하는 장부라면 이름과 무관하게 실패다.
- 새 GLIM-P를 열려면 관계 수와 함께 raw row를 늘리지 않는 새 상태 불변량이 필요하다.

따라서 C/P 분리의 차이는 **장부를 해결했다는 것**이 아니라 **장부가 숨어 들어갈 층과
성능 소유권을 명확히 드러낸다는 것**이다.

## 5. 채택할 프로젝트 경계

```text
text / character
    |
    v
GLIM-C
  reversible compile / parse
  legal grammar
  exact legal output
  partial-jamo and OOV fallback
    |
    | character-level observation and legal-output contract only
    v
GLIM-P
  learned predictive state
  dynamic contextual relation
  prediction and credit
```

역방향 출력에서도 GLIM-P가 문맥 점수를 만들고 GLIM-C는 그 점수를 합법 프로그램으로
실행·정규화한다. GLIM-C의 내부 bit/choice 실행은 GLIM-P의 persistent state를 바꾸지
않는다.

### GLIM-C가 소유할 수 있는 주장

- exact legal generation
- reversible program/compiler correctness
- partial-jamo와 open-world/OOV 조립
- 결과 불변의 compiler/storage 최적화
- 같은 품질에서 실측된 저장·지연·에너지 이득

### GLIM-P가 소유하는 주장

- closed-vocabulary BPC
- 장거리 관계 기억과 선택 읽기
- scaling slope
- Transformer 대비 예측 품질

기존 xLSTM의 50M/100M/200M 점 승리는 GLIM-P의 generic 승리다. C/P 분리나 canonical
GLIM이 그 승리의 원인이라고 주장하지 않는다.

## 6. 실패사 환원 카드

```text
새 핵심 연산:
  없음. GLIM program/compiler와 generic predictor의 층 분리다.

가장 가까운 과거 계열과 파일:
  GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md
  GLIM4_01_CEPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md
  GLIM4_01_PROGRAM_LOGIT_ORACLE_POST_AUDIT_2026-08-26.md

같은 상태 불변량:
  고정 grammar 실행층 + 별도 generic predictive state.

실패 원인:
  lexical probability 비압축, program 직렬화, canonical ownership 부족.

이번 제안의 비동형 차이:
  현재 없음.

그 차이를 코드 전에 죽일 반례:
  이미 수행한 program-logit oracle이 canonical TRUE를 SHUFFLE보다 나쁘게 판정했다.
```

## 7. GLIM-P 여섯 메커니즘 상태

| 항목 | 현재 상태 |
|---|---|
| State | 새 불변량 없음 |
| Write(address, value) | 새 비장부 write 없음 |
| Compose | 관계 수에 선형 장부를 늘리지 않는 합성식 없음 |
| Read(query, state) | 새 선택 읽기 없음 |
| Credit | 새 자연 next-loss credit 경로 없음 |
| LegalOutput | GLIM-C가 제공 가능 |

LegalOutput 하나만 분리했다고 일반 예측기관이 발명되는 것은 아니다. 따라서 새 GLIM-P
알고리즘 판정은 `BLOCKED_NO_MECHANISM`이다.

## 8. 지금 할 것과 하지 않을 것

### 채택

- 저장소와 문서의 개념 경계로 `GLIM-C / GLIM-P` 명칭을 사용한다.
- GLIM-C 성공과 GLIM-P 성공을 별도 결과로 기록한다.
- GLIM-C에는 corpus-growing relation table을 금지한다.
- GLIM-P 실험은 새 상태 불변량이 생기기 전까지 열지 않는다.

### 차단

- CEPS hidden, layer, LR, choice embedding 튜닝
- frozen P + program decoder 재실험
- program/tree coefficient 수 조정
- LCC·suffix 장부를 의미기관으로 재명명
- SNN·binary·fast-weight를 P의 새 이름으로 붙이는 실험
- 코드, 학습, GPU 실행

## 9. 다시 열리는 조건

GLIM-P는 다음 중 하나가 생길 때만 새 후보 감사를 시작한다.

1. 자연자료에서 canonical TRUE가 matched TOKEN/SHUFFLE보다 관계 잔차복잡도를 크게 줄인다는 새 증거.
2. finite automaton, table/cache, generic RNN/SSM, attention, fast-weight로 환원되지 않는 새 상태 불변량.
3. `State/Write/Compose/Read/Credit/LegalOutput` 여섯 식과 코드 전 반례를 모두 통과한 후보.
4. 사용자가 clean full-LM 또는 무벡터 조건을 명시적으로 변경.

그 전까지 이 분리는 **좋은 프로젝트 경계**지만 **새 Transformer 격파 알고리즘**은 아니다.

## 10. 최종 판정

```text
맞음:
  GLIM-C와 GLIM-P를 분리하면 compiler 성과와 예측 성과를 정직하게 보존할 수 있다.

틀림:
  이 분리 자체가 거대 장부 문제를 해결하거나 Transformer를 이기는 새 원리라는 주장.

미확인:
  장부 없이 관계를 압축·합성·선택 읽기하는 새 GLIM-P가 존재하는지.

실행 판정:
  프로젝트 경계는 채택한다.
  동일 CEPS/decoder 실험은 BLOCKED_REPEAT로 실행하지 않는다.
  새 GLIM-P는 BLOCKED_NO_MECHANISM으로 실행하지 않는다.
```
