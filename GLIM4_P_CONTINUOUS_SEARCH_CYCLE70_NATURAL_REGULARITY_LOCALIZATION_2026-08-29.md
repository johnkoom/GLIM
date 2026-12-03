# GLIM4-P 연속 이론탐색 70차 — GLIM 고유 자연규칙성 위치 재선별

작성일: 2026-08-29  
상태: `STRONG_LOCAL_BIT_PRIOR_CONFIRMED__NONLOCAL_RELATION_SIGNAL_NOT_FOUND`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_70
```

## 목적

69차는 unseen relation을 생성하려면 GLIM이 소유한 자연 귀납편향이 먼저 있어야 한다고
증명했다. 이번 차수는 기존 권위 JSON에서 가장 큰 TRUE 양성을 다시 분해해, 실제 편향이
어디에 있고 어디에는 없는지 판정한다.

## 활성 GOAL 카드

```text
활성 GOAL:
  raw GLIM 비트를 보존하면서 동적 의미·문맥 관계를 학습·보존·선택 읽기하는 고유 예측기관.

미해결 병목:
  자연자료에서 controls보다 큰 nonlocal relation birth 신호.

이번 감사의 직접 기여:
  local GLIM 성공을 nonlocal semantic law의 근거로 잘못 확대하지 않게 신호 위치를 분리한다.

직접 측정값:
  전체 TRUE-control, raw-bit intervention, far-bit intervention, path/module 증분 BPC.

우회 방지:
  새 과제 없이 기존 일반 next-choice 결과만 재선별한다.
```

## 1. 확실한 큰 양성 — executable local bit context

### 100M LCC

같은 table bit·동일 exact LCC format에서

```text
TRUE fresh-tail     3.492630 BPC
SHUFFLE             3.577879 BPC   -> TRUE +0.085248
TOKEN               3.599915 BPC   -> TRUE +0.107285
```

로 둘 다 CI 하한이 양수였다. canonical executable code가 짧은 raw-bit context에서 더 좋은
확률구조를 만든다는 증거는 강하다.

### residual bit boost 인과감사

1M time-split 결과에서도

```text
TRUE base -> full gain                  +0.126686 choice-BPC
TRUE full -> logit-only 증분            +0.049500 choice-BPC
test raw-bit 전체 순열 손실             +0.201979 choice-BPC
SHUFFLE/TOKEN에 대한 최종 절대 margin   +0.125733 / +0.066149
```

였다. 따라서 raw GLIM bit가 단순 sidecar가 아니라 local residual 예측에 실제로 쓰였다는 것은
맞다.

## 2. 끊어진 사슬 — 먼 관계로 확대되지 않음

같은 residual bit boost에서 `char_back>=4`만 순열한 효과는

```text
+0.003492 choice-BPC
CI95 [-0.000079, +0.007063]
```

으로 0을 걸쳤다. 별도 FAR lane을 만든 후속 multiscale 감사에서도

```text
selected FAR weight = 0
FAR removal loss    = 0
TOKEN margin        = +0.081982 < +0.10 gate
```

였다. 먼 feature 수를 늘리는 수리판은 이미 실패했다.

다른 비국소 후보도 같은 경계를 보였다.

| 모듈 | TRUE 고유 증분 | 판정 |
|---|---:|---|
| fragment co-occurrence graph | `+0.009771/+0.012238` | 작은 partial prior |
| reusable relation law | `+0.002122` | 큰 법칙질량 없음 |
| Boolean relation kernel | 최대 `+0.000182` | comparator가 대부분 소유 |
| live component binding | 최대 `+0.000257` | 문턱 근처도 아님 |
| CBPD proof | `0` | natural relation birth 없음 |

## 3. 신호 위치의 정확한 판정

```text
확인됨:
  canonical GLIM partial execution
  -> 근거리 raw-bit context 재사용
  -> local next-choice entropy 감소
  -> matched TRUE ownership >= 0.03 BPC

확인되지 않음:
  canonical GLIM partial execution
  -> nonlocal semantic edge type
  -> inverse content query
  -> dynamic meaning relation completion
```

즉 현재 가장 강한 GLIM 귀납편향은 **local code/morphographic recurrence**다. 이를 의미관계
prior로 부르면 틀리다.

## 4. 여섯 메커니즘에 주는 양성·공백

| 항목 | GLIM4-01/LCC가 실제 제공 | GOAL에 남은 공백 |
|---|---|---|
| State | exact order20/64 raw-bit counts | nonlocal relation identity |
| Write | observed suffix-successor count | self-born semantic address |
| Compose | table union과 경계 재계수 가능 | 작은 predictive composition law |
| Read | exact suffix/backoff | content-selective distant query |
| Credit | immediate count/residual next-loss | delayed relation edge credit |
| LegalOutput | prefix-free grammar, mass 1 | 통과 |

local base는 버릴 이유가 없지만 새 GLIM-P라고 승격할 공백도 그대로다.

## 5. 성공원리에서 다음 후보로 보존할 것

```text
양성 A:
  raw GLIM bits를 지우지 않은 exact causal path가 controls보다 실제로 좋다.

양성 B:
  큰 sparse memory와 작은 active lookup을 분리할 수 있다.

금지되는 확대:
  local bit-context gain을 nonlocal meaning/query gain으로 계산.

새 후보의 필수 차이:
  local LCC 확률을 고정 바닥으로 두고도, 새 relation module 단독 증분이
  far intervention과 TRUE-control에서 각각 >=0.03 BPC여야 한다.
```

## 근본·형식·공학 카드

- 근본 구조: canonical prefix sharing과 legal execution은 local entropy 감소에 인과적으로 쓰였다.
- 형식 계약: raw provenance와 legal joint probability는 이미 검증됐다.
- 공학 경로: LCC로 exact 저장 `2.38x` 압축했지만 100M `504MB`와 sparse latency는 큼.
- generic 부분: exact suffix count, hash lookup, post-training packing.
- GLIM 고유분: 100M matched controls 대비 `+0.085248/+0.107285 BPC`.
- 미확인 주장: 같은 prior가 장거리 의미관계까지 만든다는 것.

## 판정

```text
판정: NATURAL_PRIOR_FOUND_BUT_LOCAL_ONLY
```

이는 `NO_NEW_HYPOTHESIS` 반복이 아니라 탐색입력을 바꾼다. 앞으로 후보는 GLIM4-01/LCC의
강한 local 성공을 보존하되, 그 수치를 자기 성과로 합산하지 못한다. 새 relation mechanism은
고정 local base 위의 **증분 far ownership**으로만 심판한다.

코드·학습·GPU는 열지 않는다. 다음 문헌감사는 vector 없이 long-range binding을 만든다고
실증한 구조 중, raw occurrence provenance와 explicit inverse query를 동시에 가진 것만 찾는다.

## 내부 근거

- `GLIM4_LCC_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_LCC_FINAL_ALGORITHM_SPEC_2026-08-26.md`
- `GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_1M.json`
- `GLIM4_01_MULTISCALE_RESIDUAL_BIT_ROUTER_1M.json`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE61_INCREMENTAL_BINDING_SIGNAL_CENSUS_2026-08-29.md`
- `GLIM4_P_CBPD_1_10_50_VERDICT_2026-08-29.md`

