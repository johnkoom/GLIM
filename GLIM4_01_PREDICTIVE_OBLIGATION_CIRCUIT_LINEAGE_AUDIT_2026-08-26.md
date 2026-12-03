# GLIM4-01 예측의무 회로 계보 감사

작성일: 2026-08-26  
상태: `REJECT_BEFORE_EXPERIMENT__DUPLICATE_AND_NO_NATURAL_010_LOWER_BOUND`

## 검토한 단일 후보

GLIM 사건비트가 trigger를 만족하면 미래 출력 제약을 고정 상태에 쓰고, exact retain으로
유지하다가 learned release predicate가 열릴 때 합법 GLIM 출력에 한 번만 사용한 뒤 지우는
`predictive obligation circuit`을 검토했다. write/read를 따로 학습하지 않고 같은 시간규칙의
시작과 종료로 묶어 지연 credit을 국소화한다는 후보였다.

## 수학적 판정

고정 `M`비트 상태와 유한 GLIM phase에서 trigger/retain/release/clear는 하나의 결정적
유한상태 전이식이다. 미래의무라는 이름은 raw-past 저장보다 해석은 낫지만, 계산 종류는
`predictive state + gated write/retain/erase`와 같다. 따라서 새 후보가 되려면 자연 한국어에서
TRUE GLIM만 작은 trigger-release 회로를 갖고 matched SHUFFLE/TOKEN은 갖지 못한다는
구조복잡도 분리와 full-LM `+0.10 BPC` 하한이 필요하다.

## 기존 실패계보와의 중복

| 후보 요소 | 이미 검증된 계보 | 판정 |
|---|---|---|
| trigger에서 pending value 기록 | 102B/C/F의 pending role/value, 102I 관계조건 write/retain | `DUPLICATE` |
| retain 후 경계에서 release/reset | 102F event-close reset, 105A read 후 즉시 erase | `DUPLICATE` |
| 익숙한 상태에서 다음 상태 회수 | 103D event-state q7 transition | `FAILED_READ_ADDRESS` |
| write/retain/erase 시간법칙 | 110L ternary event operator | `SURFACE_WORD_LAW_ONLY` |
| 미래예측 상태의 생성 | 214G 합성 PASS, 219A 자연 K=1 | `NATURAL_STATE_NOT_BORN` |
| delayed local credit | 155 eligibility, 375Q/420P/465P credit 계보 | `NO_NATURAL_TARGET_SIGNAL` |
| exact 운반 뒤 출력 사용 | CELC mismatch 0, far64 약 98%, latch weight 0 | `SELECTION_FAIL` |

직접 수치도 같은 결론이다.

- 102I: validation 문장경계 write `96.1551%`, retain `3.8449%`; BPC 변화 `+0.000004` 수준.
- 103D: active coverage `62.759%`였지만 strongest control 대비 next-state bit accuracy
  `-0.0073`, shuffled value 대비 `-0.0002`.
- 110L/M: exact word ternary 변환은 heldout state 복원 `+0.251419`까지 강했지만 의미별
  channel 정렬은 endpoint-matched control 대비 `+0.000756`뿐이었다.
- CELC: transport exact mismatch `0`인데 independent calibration이 모든 arm에서 read weight
  `0`을 선택했다.

## `+0.10 BPC` 하한

현재 자연 GLIM 소유 신호의 강한 값은 TRDG `+0.07402 BPC`다. 예측의무 후보가 이 축과
독립이라는 증거도 없고, trigger-release가 추가로 덮는 자연 질량과 사건당 matched-control
이득도 관측되지 않았다. 따라서 등록식

```text
full-LM 보수 하한 = 적용질량 * 사건당 TRUE-control 이득
```

의 계산 가능한 하한은 `0`, 낙관적으로 기존 TRDG를 전부 계승해도 `0.07402`라 문을
통과하지 못한다.

## 최종 결정

`predictive obligation circuit`은 새 실험으로 열지 않는다. trigger 종류, latch 수,
release threshold를 바꾸는 탐색도 금지한다. 이번 종합검토가 남긴 병목은 다음 하나다.

> 자연 문맥의 어느 미래 차이가 현재 GLIM 부분구조로 구별 가능하고, 그 구별이
> SHUFFLE/TOKEN보다 큰 예측동치 압축을 만드는지 아직 구성하지 못했다.

다음 실험은 이 구별을 코드 전에 구성적으로 증명하고, train-only 적용질량으로
`>=0.10 BPC` 하한을 계산한 단일 후보가 생길 때만 연다.

## 근거

- `GLIM4_01_CANONICAL_EVENT_LATCH_CIRCUIT_종합판정.md`
- `GLIM4_01_FIXED_STATE_WRITE_READ_CREDIT_NO_GO_2026-08-26.md`
- `GLIM4_01_PREDICTIVE_LOGIC_STATE_LINEAGE_AUDIT_2026-08-26.md`
- `GLIM3_102I_결과판정.md` (`git 0446671^`)
- `GLIM3_103D_결과판정.md` (`git 0446671^`)
- `GLIM3_110L_결과판정.md` (`git 0446671^`)
- `GLIM3_110M_결과판정.md` (`git 0446671^`)
- `GLIM3_155_국소쓰기신용_결과판정.md` (`git 0446671^`)
- `GLIM3_375Q_결과판정.md`
- `GLIM3_689_TRDG_AUDIT.json`
