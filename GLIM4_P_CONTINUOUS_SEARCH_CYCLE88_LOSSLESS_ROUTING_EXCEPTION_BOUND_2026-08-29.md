# GLIM4-P 연속탐색 Cycle 88 — GLIM 후보라우팅의 무손실 예외정보 하한

작성일: 2026-08-29  
대상: `GLIM4-P/RAPI`  
상태: `STRONG_LOCAL_ROUTER_OWNERSHIP_CANNOT_BE_LIFTED_BY_A_SUCCINCT_LEDGER`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
활성 GOAL:
  raw GLIM bit를 보존하며 동적 관계를 쓰고 선택 읽기하는 고유 일반 예측기관.

현재 병목:
  자연 비국소 relation module의 matched incremental ownership >= 0.03 BPC가 없다.

이번 감사의 직접 메커니즘:
  기존 자연결과 중 GLIM ownership이 컸던 CJTPR/CJTCER 후보라우터를
  Cycle87의 near-entropy 장부로 무손실화할 수 있는지 정보하한으로 판정한다.

직접 측정값:
  shortlist recall, excluded vocabulary, exception value bits,
  ideal fallback 연산량, incremental BPC ownership.

우회 방지:
  새 라우터·K 튜닝이 아니라 저장된 원결과의 무손실 가능성만 감사한다.
```

## 원양성의 정확한 범위

`CJTPR`은 초·중·종 marginal product로, `CJTCER`는 조건부 삼항 interaction으로
다음 한글 후보를 골랐다. 최종 점수는 동결 dense joint head가 담당했다.

| 결과 | 전체 후보 | shortlist | gold recall | dense top1 retention | TRUE-SHUFFLE recall |
|---|---:|---:|---:|---:|---:|
| CJTPR | 2,561 | 141 | `0.81909` | `0.95422` | `+0.10291` |
| CJTCER | 2,561 | 141 | `0.84424` | `0.95203` | `+0.05511` |

따라서 GLIM 초·중·종이 **local output 후보검색**에 유용한 것은 확인됐다. 하지만 가장
좋은 CJTCER도 실제 정답을 `15.576%` 제외했다. hard shortlist가 제외 후보에 확률 0을
주면 그 사건의 NLL은 무한대이므로 합법 LM이 아니다.

## 정리 — shortlist 예외정보 하한

각 예측 site `t`의 shortlist를 `C_t`, 전체 출력집합을 `Y`, `|Y|=V`, `|C_t|=K`라 하자.
서로 다른 `M`개 miss context에서 실제 정답이 `Y - C_t`의 어느 원소인지 임의로 달라질 수
있다고 하자.

그 miss assignment 수는 최소 `(V-K)^M`이므로, 이를 exact 예외장부로 고치려면

```text
bits(E) >= M * log2(V-K)
```

가 필요하다. Cycle87의 succinct retrieval은 context key 저장비를 거의 제거할 수 있지만
이 **예외값 정보**는 제거하지 못한다.

CJTCER 수치를 대입하면

```text
V-K                         = 2,420
log2(V-K)                   = 11.2408 bits/miss
miss rate                   = 0.15576
distinct-miss 최악 하한     = 1.7509 bits/site
```

이다. 실제 문맥이 반복되면 `M`은 miss event 수보다 작을 수 있지만, 서로 다른 문맥의 정답
조건부 엔트로피만큼은 그대로 남는다. 이를 학습 parameter라고 부르지 않아도 배포 모델
상태인 것은 변하지 않는다.

## 완전 fallback도 원래 18.16배를 보존하지 못한다

miss를 미리 완벽하게 아는 oracle이 그때만 제외 후보 전부를 평가한다고 해도 예상 후보수는

```text
K + p_miss * (V-K)
= 141 + 0.15576 * 2,420
= 517.94
```

이므로 이상적 상한도 `2,561 / 517.94 = 4.94x`다. 보고된 `18.16x`는 lossless 계산비가
아니었다. 실제 배포에서는 정답을 보기 전에 miss 여부를 알아야 하므로 이보다 더 어렵다.

기존 target-open oracle은 OOV composition headroom이 컸지만, target-free conflict router는
generic gain `-0.00062 BPC`, 새 ㅋ에서 `+0.00639 BPC`로 실패했다. 부분주소 trust/successor/
context/online 장부 659~662도 다음처럼 닫혔다.

- 신뢰도 전이: generic `-0.04229 BPC`
- 고정 successor 장부: GLIM 소유권 최대 약 `+0.00843`
- 계층 문맥 부분키: GLIM 소유권 최대 약 `+0.00988`, SHUFFLE 열세도 존재
- causal online 장부: 절대이득은 컸지만 exact TOKEN이 TRUE보다 `+0.32000~0.72039`

즉 miss detector나 exception key를 GLIM proper-part에서 target-free하게 만드는 양성은 없다.

## RAPI와 결합한 수기 환원

tempting candidate를 `GLIM router + succinct exception ledger`로 쓰면 여섯 항은 형식상
다음처럼 채울 수 있다.

```text
State:       local shortlist C_t와 exact exception map E
Write:       miss context key -> excluded gold target
Compose:     두 exception map의 context-shifted union
Read:        현재 context key가 있으면 target correction 조회
Credit:      miss NLL로 해당 exception row를 추가·삭제
LegalOutput: shortlist와 fallback mass를 함께 normalize
```

그러나 이 Write는 관측된 gold 뒤에만 가능하고, 새로운 context에서 inverse query를 만드는
법칙이 아니다. `Compose`는 distinct miss 수만큼 커지며, full context key를 쓰면 exact suffix
cache이고 proper-part를 쓰면 659~662의 충돌과 TOKEN 열세로 돌아간다.

따라서 새 상태 불변량이 아니라

```text
local structural router + target exception table
```

이며 F7 exact ledger 계열과 동형이다. RAPI의 E/D/H/w certificate도 miss를 예측하는 자연
술어가 먼저 있어야 하므로 병목을 순환정의한다.

## 0.03 이상처럼 보인 다른 양성의 재분류

- `TRDG +0.074022`, `GRDC +0.032076`: 전체 relation code 차이이며 global/within-event와
  previous-relation state가 분리되지 않았다. 후속 relation-lane canonical 증분은 `+0.002122`.
- canonical labeled-address 전체 증분 `+0.034388`: far lane의 TRUE-SHUFFLE 증분은
  `-0.000353`.
- GLIM4-01/LCC의 큰 ownership: 강한 local raw-bit/합법출력 prior이며 far relation 증거 아님.
- CJTPR/CJTCER: 강한 local shortlist recall ownership이나 무손실·BPC·비국소 state 아님.

따라서 현재 저장된 자연 양성 중 RAPI의

```text
nonlocal + lossless + incremental TRUE-SHUFFLE/TOKEN >= 0.03 BPC
```

를 만족하는 것은 여전히 0건이다.

## 판정

```text
맞음:
  GLIM 초·중·종은 작은 local candidate set을 더 잘 만든다.
  succinct bit장부는 miss correction의 key overhead를 크게 줄일 수 있다.

틀림:
  큰 장부를 붙이면 lossy GLIM router가 그대로 lossless general predictor가 된다.
  recall ownership을 nonlocal BPC ownership으로 계산한다.

미확인:
  gold를 보지 않고 miss를 예측하는 새 GLIM-owned certificate가 존재한다.
```

최종 상태는
`BLOCKED_REPEAT__LOCAL_ROUTER_PLUS_EXCEPTION_LEDGER_IS_NOT_A_NEW_GLIM_P_STATE`.

코드·학습·GPU는 열지 않는다. 다음 탐색은 shortlist·OOV·부분키가 아니라, raw next-loss에서
miss/관계의 **원인을 사전에 증명하는 discrete causal abstraction** 문헌으로 이동한다.
