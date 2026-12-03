# GLIM4 GRB 단일실험 후 전체 실패사 감사

작성일: 2026-08-26  
판정: `KILL_GRB__STATIC_FORM_RULE_IS_NOT_PREDICTIVE_BRAIN`

## 1. 봉인 결과

사전등록한 GRB는 100M LCC의 `count=2` 장부를 지우고, 조회 실패 때 1M train-only
C5X Boolean 규칙을 쓰는 단일 후보였다. 자연 결과는 실패다.

| 항목 | 결과 | 판정 |
|---|---:|---|
| TRUE checkpoint | `504,176,539 -> 382,908,186 B` | `0.75947x`, 저장 PASS |
| 제거한 TRUE row | `10,160,521` | 정확히 total=2 |
| TRUE FULL / PRUNE / GRB | `3.492630 / 3.492193 / 3.499238 BPC` | GRB 악화 |
| TRUE 규칙이득 PRUNE-GRB | `-0.007045`, CI `[-0.020139,+0.005313]` | FAIL |
| SHUFFLE 규칙이득 | `+0.001410` | 기준 |
| canonical ownership | `-0.008455`, CI `[-0.022468,+0.004252]` | FAIL |
| finite/legal/normalization | 전부 통과 | 구현 PASS |

검증 꼬리를 연 직후 기존 함수 인자 누락으로 첫 실행이 멈췄다. 점수는 하나도 계산되지
않았다. 코드를 고친 뒤 새 exact gate를 통과했고, 이미 생성된 규칙 blob·node·source SHA가
재생성본과 동일할 때만 checkpoint를 재사용했다. 모델·가설·문턱은 바꾸지 않았다.

## 2. 직접 원인과 근본 원인

### 직접 원인

규칙은 1M 일반 bit-choice 분포를 배웠지만 실제 투입처는 100M에서도 exact long row가 없는
희귀 문맥이었다. 학습분포와 사용분포가 다르다. 더구나 C5X residual은 자기 grammar-node
prior에 대해 보정됐지, 강한 order20 backoff의 오차를 보정하도록 학습되지 않았다.

- 규칙 standalone 추정 BPC: TRUE `6.7986`
- 강한 LCC BPC: TRUE `3.4926`
- missing long query 중 실제 규칙 사용률: TRUE `0.405%`
- 쓰인 규칙은 canonical에서 이득이 아니라 손상을 냈다.

따라서 이 실패는 규칙 수나 깊이 부족만으로 설명하면 틀리다. **잘못된 오차를 학습한
정적 규칙을 다른 조건부 분포에 접붙인 것**이 직접 병목이다.

### 근본 원인

GRB는 이름과 달리 predictive brain이 아니었다. 현재 GLIM 형식과 가까운 과거 비트에서
다음 출력비트를 고르는 정적 forest였고, 문맥에서 새 정보를 획득·보존·갱신하는 상태가
없었다. 즉 다음 세 층 중 1번을 3번처럼 사용했다.

1. GLIM program/grammar: 합법 조립과 국소 구조 공유
2. episodic memory: 실제 과거 연결을 저장한 LCC row
3. shared predictive state: 여러 과거에서 재사용되는 미래규칙

GLIM 형식은 1번에는 강하지만 3번의 의미·연결정보를 공짜로 주지 않는다. count=2 row가
담던 것은 실제 관측 연결이다. 형식규칙이 그 연결을 보지 않고 대체할 수 있다는 가설이
틀렸다.

## 3. 전체 실패사와 합친 판정

1. GACTM/674~679/CEPS/program-logit oracle은 문법공유가 lexical probability를 그대로
   압축하지 못함을 보였다. GRB도 같은 경계를 long-context fallback에서 재확인했다.
2. 700/701과 704~706은 generic sequence 몸통은 강할 수 있어도 canonical GLIM 작용자의
   큰 소유분이 없음을 보였다.
3. 214/219 계보와 predictive quotient automaton은 미래동치 상태의 탄생·연결·coverage를
   확보하지 못했다. 따라서 단순 Boolean state/상태수 조정으로 돌아가면 재탕이다.
4. pointer/episode/resonance 계보는 실제 과거를 읽으면 이득이 나지만 TRUE가 matched
   control보다 강하지 않았다. 그것은 공유 뇌가 아니라 작은 외부장부였다.
5. LCC만 성공한 이유는 모델이 절대 읽지 않는 count=1 row를 exact하게 제거했기 때문이다.
   count=2는 읽히는 상태라 삭제가 불변량이 아니며, 이번처럼 근사 대체가 필요하다.
6. 이번 PRUNE 수치가 FULL보다 `0.000437 BPC` 낮았다고 count=2 삭제를 승격하면 틀리다.
   사전등록된 독립 CI가 없고 SHUFFLE에서는 반대였으며, 핵심 공유규칙 gate도 실패했다.

반복 법칙은 다음이다.

```text
문자 형식의 공유 != 문맥 미래분포의 공유
국소 규칙 정확도 != exact-memory miss에서의 보정 정확도
저장 축소 != predictive brain 탄생
```

## 4. 기본가설 재점검

유지:

```text
GLIM은 실행 가능한 조립언어다.
검증된 소유분은 합법성, 미관측 조립, 국소 연산공유다.
```

반증:

```text
국소 GLIM Boolean 형식규칙을 LCC miss에 붙이면
episodic row를 shared predictive weight로 바꿀 수 있다.
```

미확인:

```text
100M long-context posterior 자체가 canonical GLIM bit 위에서
matched SHUFFLE/TOKEN보다 작은 공유회로로 압축 가능한가.
```

이 마지막 문장은 GRB가 시험하지 않았다. GRB는 table posterior를 학습하지 않았기 때문이다.

## 5. 다음 한 후보를 열 수 있는 조건

다음 자연모델을 바로 만들지 않는다. 먼저 validation을 쓰지 않는 **LCC posterior
compressibility oracle** 한 개만 허용한다.

- 입력: 100M LCC의 실제 64-bit context key
- 목표: 해당 row의 smoothed next-bit posterior와 order20 residual
- 분할: key hash로 train/heldout row 고정
- 연산: mask/XOR/popcount 기반 공유 Boolean 회로
- 대조: 동일 row-count·count-weight의 TRUE/SHUFFLE/TOKEN
- 통과조건: 같은 heldout posterior 손실에서 TRUE 회로가 control보다 유의하게 작고,
  실제 100M 적용질량을 반영해 `>=0.05 BPC` 하한을 만들 것

이 oracle이 실패하면 shared-rule compression 경로를 닫는다. 통과할 때만 그 회로를 LCC
fallback 또는 replacement로 자연실험한다. tree 깊이·규칙 수를 순회하며 자연 검증을 보는
행위는 금지한다.

## 6. 승격 경계

- GRB 모델: 폐기
- GRB checkpoint: 실패 증거로만 보존
- LCC 100M: 현 GLIM4 기준 유지
- 새 brain: 아직 없음
- 다음 단계: 자연실험이 아니라 train-table posterior oracle 1개

## 근거

- `GLIM4_GRB_ONE_EXPERIMENT_CONTRACT_2026-08-26.md`
- `GLIM4_GRB_EXACT_GATE_R2_20260826.json`
- `GLIM4_GRB_ONE_EXPERIMENT_100M_20260826.json`
- `GLIM4_LCC_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_BASE_HYPOTHESIS_DIRECTION_AUDIT_2026-08-26.md`
- `GLIM4_01_CEPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_GOPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_01_PREDICTIVE_LOGIC_STATE_LINEAGE_AUDIT_2026-08-26.md`

