# GLIM4-P 연속 이론탐색 33차 — parameterized-string binding 환원

작성일: 2026-08-29  
상태: `CYCLE_33_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_33
```

## 후보

raw GLIM program의 첫 등장은 `0`, 재등장은 직전 같은 program까지의 거리로 바꾸는
`prev-encoding`을 사용한다. 이름을 바꿔도 같은 equality/binding pattern이 남는다.

```text
State:       current prev-encoded pattern + pattern successor index
Write:       literal GLIM identity의 last occurrence 갱신
Compose:     경계 이전 last occurrence를 보정한 pattern 결합
Read:        현재 parameterized suffix와 맞는 과거 successor 집계
Credit:      next-choice code length
LegalOutput: GLIM-C branch mask
```

## 양성 원리

parameterized matching은 변수·상수를 일대일 rename한 구조를 직접 찾으며, streaming에서도
고정 pattern은 sublinear space로 찾을 수 있다.
https://arxiv.org/abs/1109.5269

## 예측기관 환원

- 고정 pattern을 찾는 것과 unknown next distribution을 학습하는 것은 다르다.
- 모든 발견 pattern과 successor를 보존하는 p-suffix index는 `n log sigma + O(n)` bits로
  입력 길이에 선형이다. https://arxiv.org/abs/1603.07457
- index를 버리고 bounded recent pattern만 쓰면 variable-order context automaton이다.
- pattern을 작은 규칙으로 압축하면 nominal Horn/anti-unification 계열이다.
- exact literal equality와 first-occurrence rank는 일대일 code permutation에도 보존되므로
  TRUE와 TOKEN에서 동일하다.
- 표면 반복은 binding은 주지만 술어·역할·query를 정하지 않는다.

## 판정

`BLOCKED_LEDGER_AND_CODE_INVARIANT__EQUALITY_PATTERN_IS_NOT_GLIM_SEMANTICS`

prev 거리폭, p-suffix index, wildcard 수를 조정하는 실험은 열지 않는다.
