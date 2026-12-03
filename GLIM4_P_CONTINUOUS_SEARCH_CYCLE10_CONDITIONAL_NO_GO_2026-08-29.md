# GLIM4-P 연속 이론탐색 10차 — 조건부 no-go 정리

작성일: 2026-08-29  
상태: `CONDITIONAL_NO_GO_PROVED__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_10
```

## 정리 1 — 가역 GLIM 부호는 의미정보를 추가하지 않는다

문자 `x`와 canonical GLIM program `phi(x)`가 서로 정확히 복호되면 닫힌 어휘에서

```text
I(phi(X); future) = I(X; future)
```

이다. GLIM은 제한된 모델의 parameter sharing, 미관측 조립, legal execution,
hardware cost를 바꿀 수 있지만 일반 의미정보량을 공짜로 늘리지 않는다.

## 정리 2 — bounded exact arbitrary binding은 불가능하다

`n`개 주소 각각에 `r`개 가능한 값을 독립적으로 쓴 뒤 임의 query를 정확히 답하려면
`r^n`개의 relation map을 구별해야 한다. `M` bit 상태는 최대 `2^M`개이므로

```text
2^M >= r^n
M >= n log2(r)
```

이다. row, slot, attention KV, tape, finite-field syndrome, oscillator phase, Boolean latch 중
무엇으로 표현해도 finite-precision 정보하한은 같다.

## 정리 3 — “vector로 표현 불가”는 계산 기준이 아니다

모든 finite state는 one-hot vector로, 모든 finite transition은 그 위 tensor/행렬로 표현할
수 있다. 따라서 새로움은 vector 표현 가능 여부가 아니라 다음 인과 차이로 판정해야 한다.

```text
canonical GLIM literal이 직접 상태전이를 실행하고,
그 실행이 matched TOKEN/SHUFFLE에는 없는 더 작은 법칙/더 낮은 NLL을 만드는가?
```

## 자연어 근사판에서 남는 유일한 열린 문

일반 next-symbol prediction은 모든 임의 관계의 exact recall을 요구하지 않는다. 따라서
논리적 불가능성까지 증명된 것은 아니다. 열린 가능성은 하나뿐이다.

```text
K(natural predictive relations | learned law, canonical GLIM)
  <<
K(natural predictive relations | equally budgeted TOKEN/SHUFFLE law)
```

즉 자연 분포의 큰 질량이 canonical GLIM literal에만 작은 회로로 압축되어야 한다.

하지만 현재 직접증거는 반대다.

- reusable relation-law canonical 고유분: `0.002122 choice-BPC`.
- macrocode TRUE는 SHUFFLE보다 `-0.006690 BPC`, TOKEN보다 `-0.387586 BPC`.
- predictive quotient 연결은 local보다 `-0.028605 BPC`.
- GAST 자연 적용질량 `0.027%`, gain `-0.000016 BPC`.
- GLIM word-program 고유 재사용 질량 `0.0505%p`.

## 정확한 결론

```text
PROVED:
  fixed state + no ledger + arbitrary exact binding의 동시달성은 불가능.
  reversible GLIM recoding alone은 semantic information을 늘리지 않음.

NOT PROVED:
  어떤 bit-native 제한모델도 유한 benchmark에서 Transformer를 이길 수 없다는 주장.

EMPIRICALLY UNSUPPORTED:
  canonical GLIM 구조가 자연 의미관계를 큰 질량으로 압축한다는 주장.
```

따라서 현재 READY 후보가 없는 이유는 탐색을 일찍 멈췄기 때문이 아니라, 남은 유일한 열린
가정에 양성 자연증거가 없기 때문이다. 그래도 활성 GOAL은 종료하지 않는다. 다음 탐색은
새 문헌에서 `canonical symbolic code가 matched random code보다 natural predictive circuit
complexity를 줄인` 직접 사례가 나오는지에만 집중한다. 기존 상태기계 이름 조합은 더 만들지
않는다.
