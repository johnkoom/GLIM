# GLIM4-01 Canonical Event Latch Circuit 종합판정

작성일: 2026-08-26  
상태: `WHOLE_HISTORY_REVIEW_COMPLETE__NO_NEXT_EXPERIMENT_OPENED`

## 최종 판정

`KILL_CANONICAL_EVENT_LATCH_CIRCUIT__WRITE_WITHOUT_CONTEXTUAL_READ_IS_NOT_SELECTION`

CELC는 먼 과거 비트를 정확히 보존했지만, **현재 문맥에 필요한 과거를 고르지 못했다.**
오류는 상태 운반이나 배관이 아니라 선택 원리다. latch 수·gap·깊이·벌점을 바꾼 재시험과
1M 확대는 하지 않는다.

## 직접 결과

| arm | parent BPC | full BPC | latch 순이득 | calibration latch weight | latch splits | test age>=64 union |
|---|---:|---:|---:|---:|---:|---:|
| TRUE | 6.860812 | 6.860812 | **0.000000** | **0.00** | 311 | 97.95% |
| SHUFFLE | 7.077410 | 7.077410 | **0.000000** | **0.00** | 365 | 97.66% |
| TOKEN | 7.324730 | 7.324730 | **0.000000** | **0.00** | 322 | 98.00% |

- streaming latch 불변량: 4,096 step, 4 pair, mismatch `0`.
- TRUE train 선택점수: `3.0469~9.6674`; test read union `99.97%`.
- node-conditional latch shuffle delta와 CI95 low: 모두 `0`.
- TRUE의 최종 SHUFFLE/TOKEN 격차 `+0.216598/+0.463919 BPC`는 기존 C5X 부모의
  canonical bit-law 격차다. 새 latch가 만든 값이 아니다.
- 불변량·동일 frame multiset·control 완전이동·finite·far64 활성은 통과했다.
- `+0.10`, 두 ownership margin, 양수 latch weight, 인과 shuffle CI는 전부 실패했다.

따라서 실행 오류나 기억 소실로 결과를 돌릴 수 없다. 장거리 상태는 실제로 도착했고,
독립 calibration이 세 arm 모두에서 그 상태를 버렸다.

## 근본 원인

CELC의 write는 `GLIM bit j가 바뀌면 그때의 bit k를 저장`으로 정확하다. 그러나 read는
`age>=9`이면 같은 grammar node의 모든 미래 문맥에 저장값을 내민다. 현재 문맥 `q_t`와
저장 사건을 대응시키는 주소나 관계가 없다.

즉 CELC가 고른 것은 **과거 시점**이지 **현재 질문에 필요한 과거**가 아니다. 64개 latch의
far64 union이 약 98%라는 값도 장기기억 성공률이 아니다. 드물게 갱신되는 latch 하나만
있어도 OR-union은 거의 항상 켜진다. 이는 오래된 값의 존재이지 유용한 호출이 아니다.

train에서는 3,306개 후보를 훑은 뒤 높은 잔차상관과 수백 개 split이 나왔지만, 독립
calibration weight가 세 arm 모두 정확히 0이었다. 다중선택 벌점 부족은 표면 증상이다.
벌점을 키워도 `현재 문맥과 과거 사건의 대응관계`는 생기지 않는다.

## 전체 실패사와 합친 원인

장거리 예측에는 세 항이 동시에 필요하다.

```text
W: 무엇을 언제 쓸지
R: 현재 문맥이 어떤 보존값을 읽을지
C: 먼 미래 오차가 맞는 W-R 짝에 credit을 줄지
```

CELC는 exact transport와 고정 W만 해결했다. 내용 조건 R과 W-R 지연 credit은 없다.

| 계보 | 확인된 사실 | 이번 판과의 연결 |
|---|---|---|
| Shared Operator | exact tape/readout은 1.0, learned state transport는 COPY32 `0.553824` | 운반 문제가 실제였지만 CELC는 이미 해결함 |
| 153, 118A, 119 write | 행동은 발동해도 자연 역할주소를 잘못 씀 | 구조 사건 발생과 예측 관련성은 다름 |
| 102C query read | BPC는 `0.0089` 개선됐지만 S/O gate가 전역 O 편향으로 붕괴 | 일반 CE는 read 의미를 배정하지 못함 |
| 103M/N, 109E replay | 외부에서 정확 주소·질의를 주면 replay는 작동 | 저장·조회 가능성과 자율 획득은 별개 |
| Persistent Resonance | TRUE 고유이득 `0.107009`, TOKEN `0.099865` | 내용 matching은 거의 범용 복사 |
| Predictive Error Clock | TRUE `+0.478419`, SHUFFLE `+0.611811`, TOKEN `+0.706209` | 일반 오류기반 선택은 GLIM 소유가 아님 |
| Parallel Role Tapes | exact role history 순이득 `+0.009777` | 보존량을 늘려도 선택법이 없으면 작음 |

전체 계보가 가리키는 병목은 `기억 용량`이 아니라 **자연 next-bit loss만으로 W와 R의
같은 원인을 묶는 credit 법칙**이다.

## 단순 수리 금지

- read gate 추가: 새 credit 원리 없이는 102C의 전역 편향 재탕이다.
- key/value·pointer 추가: 작동하면 기존 ledger/cache/replay가 되고 고정상태 계약을 깬다.
- W/R Boolean 규칙을 자유학습: 유한 DFA인 214/219 계보로 환원된다.
- latch 수·trigger·gap·tree·MDL 조정: 사전봉인 위반이며 선택 원리를 바꾸지 않는다.
- 1M 확대: 100K 자살선 실패로 금지한다.

## 다음 실험 전 이론 관문

수학적으로 `M`비트 결정상태는 언제나 유한상태 전이기다. 따라서 “DFA로도 표현되지
않을 것”은 불가능한 조건이다. 새로움은 상태 종류의 이름이 아니라, 같은 전이기를 훨씬
작게 만드는 GLIM 고유 인수분해·학습법·회로비용 분리에서 판정한다.

다음 판은 먼저 `write-read-credit 삼각형`을 하나의 GLIM 부분전이로 묶는 새 상태변수를
구성해야 한다. 아래를 모두 증명하기 전에는 코드와 GPU를 열지 않는다.

1. 상태가 과거 원문 한 조각이 아니라, 현재 질의와 함께만 정의되는 예측동치량일 것.
2. write와 read가 독립 gate가 아니라 같은 canonical GLIM 부분전이의 양방향 법칙일 것.
3. delayed next-bit loss가 그 전이에 credit을 주는 식을 명시할 것.
4. 214/219식 임의 상태표의 개명, dense recurrence, sketch, pointer, ledger 재탕이 아니며
   전이 인수분해와 학습법의 새 차집합을 명시할 것.
5. TRUE에만 작은 회로가 된다는 matched TOKEN/SHUFFLE 분리와 자연 적용질량으로
   보수적 `>=0.10 BPC` 하한을 낼 것.

이 다섯 항을 만족하는 후보가 없으면 다음 실험은 열지 않고 no-go를 기록한다. 지금 후보에
read gate 하나 덧대는 것은 발명이 아니라 꽝 복권에 스테이플러 찍기다.

## 주장 경계

이 판은 100K 자연어에서 `change-triggered last-value latch` 한 메커니즘을 기각한다.
고정상태 GLIM 전체, GLIM4 전체, Transformer 비교, GLIM4-02를 기각한 결과는 아니다.

## 근거와 SHA-256

- 사전설계: `GLIM4_01_CANONICAL_EVENT_LATCH_CIRCUIT_사전설계.md`
  - `E64AB4E792001C3656C963A327C67BCCB72B1133B502BAFC00D1ACB6BC74ECE0`
- 코드: `GLIM4_01_CANONICAL_EVENT_LATCH_CIRCUIT_AUDIT.py`
  - `E2BB5CB535294D4C9CD95D7340C95A7D6687F7979DCE7DB542AA1F217ABCF2FB`
- 결과: `GLIM4_01_CANONICAL_EVENT_LATCH_CIRCUIT_100K.json`
  - `1DC7C07E2A93988CCB8026D84B3F86A2F961C9E280D71457471FF3A6FD67C287`
- 전체 계보:
  - `GLIM4_01_FIXED_STATE_GLIM_SEPARATION_NO_GO_2026-08-26.md`
  - `GLIM4_01_SHARED_OPERATOR_CAUSAL_DECOMPOSITION_판정.md`
  - `GLIM4_01_PARALLEL_ROLE_TAPES_1M.json`
  - `GLIM4_01_PERSISTENT_RESONANCE_COUNTERFACTUAL_10M_AUDIT.json`
  - `GLIM4_01_PREDICTIVE_ERROR_CLOCK_판정.md`
  - `GLIM_001_600_귀납총분석_2026-08-15.md`
  - `GLIM3_102C_결과판정.md` (`git 0446671^`)
  - `GLIM3_153_국소비트_동적쓰기행동_결과판정.md` (`git 0446671^`)
  - `GLIM3_109E_결과판정.md` (`git 0446671^`)
  - `GLIM_707_713_근본종합_2026-08-24.md`
