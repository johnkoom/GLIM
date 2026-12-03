# GLIM4-P 연속 이론탐색 97차 — TSL 유한몫 환원 교정

작성일: 2026-08-29  
상태: `USEFUL_SUCCINCT_FINITE_FACTOR__NOT_NONISOMORPHIC_GENERAL_STATE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 교정 질문

Cycle93/96의 tier-skip이 단순 fixed surface lag와 다르다는 사실만으로, 이미 봉인한
finite symbolic state와 비동형인 새 기억대수인가?

## 상태 수를 직접 센 결과

tier alphabet을 `T`, tier-local order를 `k`라 하면 상태는 최근 최대 `k-1`개 tier event다.

```text
S = union_(i=0..k-1) T^i
|S| <= sum_(i=0..k-1) |T|^i

delta(s,e) = s                         if pi(e)=epsilon
delta(s,e) = suffix_(k-1)(s pi(e))    otherwise
```

`T`와 `k`가 고정이면 상태 수는 입력 길이와 무관하게 유한하다. ITSL도 local context 폭 `m`이
고정이면 event를 유한한 `m`-context type으로 확장한 DFA다. 유한 개 multi-tier의 곱도 DFA다.

따라서 tier-skip은 무한 surface distance를 건너뛰지만 무한한 관계 identity를 보존하는 것이
아니다. 마지막 relevant **feature type**만 유지하는 구조화된 finite quotient다.

## Cycle93/96에서 실제로 새로 남는 것

```text
새롭고 유효:
  fixed raw lag가 버리는 먼 feature law를 작은 symbolic factor로 보존
  TSLIA가 fixed event alphabet의 tier salience와 pair law를 positive data에서 학습
  corpus suffix row가 아니라 O(|E_G|^2) shared rule로 표현

새 기억대수가 아님:
  DFA보다 강한 state capacity
  occurrence identity
  arbitrary address-value query
  일반 의미관계
```

즉 이것은 과거 실험 후보와 비교하면 새 **factorization**이지만, Cycle10의 상태대수 계보와
비교하면 finite-state family 안이다.

## matched control 모사

고정 한글 alphabet에서 TOKEN predictor도 GLIM compiler를 내부의 고정 회로로 실행한 뒤 같은
TSL transition을 정확히 모사할 수 있다.

```text
size(TOKEN simulator)
  <= size(TSL update) + size(fixed GLIM compiler)
```

따라서 GLIM의 가능한 우위는 점근 상태능력이 아니라 유한표본 description/sample complexity다.
canonical proper-part가 자연 tier와 맞으면 TRUE projector가 SHUFFLE/TOKEN보다 짧을 수 있다.
그러나 현대 한국어의 확인된 비국소 음운질량과 기존 far-bit 증분은 등록선보다 작다.

## 여섯 메커니즘 재판정

```text
State:       feature-level에서는 완성, 일반 relation에서는 finite collision
Write:       fixed event salience/factor는 완성, 새 semantic event birth는 미정
Compose:     finite tier transition monoid로 완성
Read:        feature transition만 완성
Credit:      positive grammar inference/MDL/count 가능
LegalOutput: GLIM-C로 완성
```

표가 feature module에는 완성돼도 GOAL의 일반 동적 의미·문맥 관계에는 완성되지 않는다.

## 근본·형식·공학 판정

```text
근본:
  canonical GLIM proper-part를 직접 tier event로 쓰는 것은 보존.

형식:
  distance invariance는 있으나 finite quotient이며 새 memory algebra가 아님.

공학:
  작은 고정 rule bank라 싸지만, 일반성을 늘리면 event/rule/state product가 커진다.
```

## 판정

```text
맞음:
  TSLIA는 GLIM의 작은 무벡터 feature-law 모듈 후보다.

틀림:
  TSL state가 finite-state 봉인계보를 깨는 비동형 일반 예측상태다.

미확인:
  finite-scale canonical description advantage가 자연 matched gate를 넘는다.
```

최종 상태는
`USEFUL_SUCCINCT_FINITE_FACTOR__NOT_NONISOMORPHIC_GENERAL_STATE`.

TSL 계열의 k·tier·context 확장은 더 탐색하지 않는다. 다음 후보는 `먼 거리`만 건너뛰는 것이
아니라 서로 다른 occurrence 관계를 구별하면서, fixed finite quotient·growing exact ledger·
dense predictive latent 중 어느 것으로도 환원되지 않는 State/Write/Read를 제시해야 한다.

## 외부 근거

- Jardine & Heinz, `Learning Tier-based Strictly 2-Local Languages`, 2016:
  https://aclanthology.org/Q16-1007/
- De Santo, `Online Learning of ITSL Grammars`, 2024:
  https://aclanthology.org/anthology-files/pdf/scil/2024.scil-1.23.pdf

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE10_CONDITIONAL_NO_GO_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE56_FIXED_ALPHABET_CIRCUIT_SIMULATION_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE93_TIER_SKIP_SUBREGULAR_STATE_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE96_TSLIA_SYMBOL_PROJECTOR_POSITIVE_BOUNDARY_2026-08-29.md`
