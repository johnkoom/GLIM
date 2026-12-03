# GLIM4 LPCO 후 전체 실패사 감사

작성일: 2026-08-26  
판정: `CLOSE_STATIC_LAST64_RULE_BRAIN__DYNAMIC_STATE_INVARIANT_STILL_MISSING`

## 1. 단일 oracle 결과

LPCO는 자연 validation을 전혀 읽지 않고, 100M LCC 장부의 실제 `64-bit key -> posterior`
함수를 key-disjoint 공유 parity 회로로 압축할 수 있는지 시험했다.

| 항목 | TRUE | SHUFFLE | TOKEN |
|---|---:|---:|---:|
| LCC teacher가 order20에서 얻는 raw BPC | `+2.5935` | `+3.1898` | `+2.7359` |
| 795-mask 회로가 얻는 raw BPC | `-0.3791` | `-0.2522` | `-0.4116` |
| teacher 회수율 | `-14.62%` | `-7.91%` | `-15.05%` |

TRUE 회로 CI95는 `[-0.9419,-0.0292]`로 0 아래다. TRUE-SHUFFLE ownership은
`-0.1269`, CI `[-0.7229,+0.3153]`; TRUE-TOKEN은 `+0.0325`지만 CI가 0을 넓게 건넜다.
strict load, fit/test key 분리, parity scalar/vector exact, finite, fit objective 감소는 모두
통과했다.

## 2. 이 결과가 새로 확정한 것

LCC 장부에는 큰 예측정보가 실제로 있다. teacher upper bound가 TRUE `+2.59 raw BPC`인 것이
그 증거다. 문제는 정보가 없어서가 아니라 **그 정보가 raw 64-bit key의 저차 parity
모양으로 공유되지 않는다**는 점이다.

회로는 327,680개 fit row에서 loss를 줄였지만 처음 보는 81,920개 key에서는 강하게
악화했다. 795개 weight가 모두 활성화됐고 canonical TRUE가 SHUFFLE보다 더 일반화하지도
않았다. 따라서 단순 underfit만 주장할 근거는 없다. mask를 늘리면 key identity를 다시
외우는 방향으로 가며 장부가 돌아온다.

## 3. GRB와 합친 근본 분해

두 실험은 서로 다른 실패를 닫았다.

1. GRB: 일반 corpus 규칙을 LCC miss에 붙이면 사용분포가 달라 실패했다.
2. LPCO: LCC posterior를 직접 목표로 줘도 unseen key에 공유되지 않았다.

즉 문제는 target mismatch만이 아니다. 현재의 정적 함수형 가설

```text
next = f(last64 GLIM bits)
```

에서 `f`를 작은 Boolean rule/forest/parity 회로로 바꾸는 경로 자체가 막혔다. 장부 성능은
비트열의 대수적 모양보다 **그 문맥이 실제 sequence에서 어떤 후속과 함께 반복됐는지**에
의존한다.

## 4. 전체 실패사와의 연결

- 문법/CEPS/program-logit 계보: 글자 형식 공유가 lexical 미래분포 공유는 아니었다.
- C5X/boosted XOR: 국소 canonical 신호는 실재하지만 강한 장거리 모델을 대체하지 못했다.
- analogical transport: 이전 GLIM 관계를 다음 관계로 옮기는 가설은 alpha 0이었다.
- pointer/resonance/episode: 실제 사건을 읽으면 좋아지지만 matched control 소유권이 없고
  외부장부로 환원됐다.
- predictive quotient/214/219: 미래동치 상태의 탄생·전이·coverage가 유지되지 않았다.
- fixed Boolean/recurrent state: exact transport 불변량 또는 자연 장기상태를 만들지 못했다.
- LCC: 읽지 않는 상태를 exact 삭제한 공학은 성공했지만 읽히는 연결을 규칙으로 바꾸는
  두 시도는 모두 실패했다.

## 5. 기본가설 판정

맞음:

```text
GLIM은 합법 조립과 국소 연산공유에 강하다.
LCC는 실제 연결정보를 많이 담는다.
```

틀림:

```text
last64 GLIM bit의 고정 algebra만으로 LCC 연결정보를 작은 정적 규칙뇌로 일반화할 수 있다.
```

미확인:

```text
sequence를 읽으며 미래동치 상태를 동적으로 만들고 안정적으로 운반하는 새 학습법이
canonical GLIM에서 control보다 더 작은 회로로 존재하는가.
```

## 6. 다음 실험 상태

현재 바로 실행할 자연 후보는 없다. forest 깊이, parity mask, MLP, ridge, state 폭을
바꾸는 것은 같은 가설의 번호판 교체라 금지한다.

다음 후보가 되려면 코드 전에 아래 세 불변량을 동시에 구성해야 한다.

1. **state birth:** 새 문맥정보가 어떤 오류증거로 새 상태를 만드는지
2. **transition closure:** 같은 상태로 합친 두 history가 다음 GLIM bit 뒤에도 같은
   predictive state로 이동하는지
3. **canonical separation:** 동일 비용에서 TRUE가 SHUFFLE/TOKEN보다 적은 state로 같은
   future loss를 내는지

이는 기존 quotient를 다시 돌리라는 뜻이 아니다. 위 세 항을 train-only 자료에서 동시에
보이는 새 구성법이 나오기 전까지 GPU 자연실험은 중단한다. 지금 필요한 것은 모델 폭이
아니라 아직 없는 **동적 상태 불변량**이다.

## 7. 보존·폐기

- 보존: 100M LCC 기준선과 exact compaction
- 폐기: GRB, LPCO parity circuit
- 닫힘: static `f(last64)` shared-rule/forest/parity 확장
- 열림: 비중복 동적 predictive-state 원리의 이론 구성만

## 근거

- `GLIM4_LPCO_ONE_ORACLE_CONTRACT_2026-08-26.md`
- `GLIM4_LPCO_EXACT_GATE_20260826.json`
- `GLIM4_LPCO_ONE_ORACLE_100M_20260826.json`
- `GLIM4_GRB_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_LCC_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_01_종합판정.md`
- `GLIM4_01_PREDICTIVE_LOGIC_STATE_LINEAGE_AUDIT_2026-08-26.md`
- `GLIM4_GOPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`

