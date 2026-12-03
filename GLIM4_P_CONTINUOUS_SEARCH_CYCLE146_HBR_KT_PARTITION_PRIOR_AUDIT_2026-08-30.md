# GLIM4-P 연속탐색 Cycle 146 — HBR-KT partition-prior 감사

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-KT`  
판정: `CRP_IS_PROPER_FIXED_PRIOR__READY_LATER_WITHDRAWN_BY_CYCLE148`

## 정정

Cycle143의 KT mixture는 finite categorical sequence에 대한 universal code로 부를 근거가 있다. 반면
partition의 `CRP(alpha=1)`은 proper exchangeable prior이지 minimax 또는 universal partition code라고
자동으로 부를 수 없다. `CRP universal code`라는 한 문구는 철회한다.

canonical unlabeled set partition `z`의 block size가 `n_1,...,n_B`일 때 고정 law는

```text
P_CRP(z | alpha=1) = product_g Gamma(n_g) / Gamma(N+1)
```

이다. 모든 set partition에 대한 합은 1이지만, `alpha=1`은 학습되지 않은 명시적 model choice다.
결과 뒤 `alpha`를 바꾸거나 arm마다 다르게 둘 수 없다.

## 필요한 toy 검사

`N=1..6`의 모든 unlabeled set partition을 enumerate해 CRP probability sum이 `1±1e-12`인지 검사한다.
partition relabel invariance도 그대로 검사한다. MAP block 수가 1 또는 N인 것은 수학 오류가 아니지만,
toy와 향후 natural result에서 각 type의 `B/N`을 반드시 보고한다.

## 범위 판정

CRP prior는 bottom partition의 가능한 집합을 줄이지 않으므로 predictive class 표현력은 유지한다.
다만 prior가 자연자료에서 과소·과대분할을 유도할 위험은 미확인이고, 이는 scalable fitter와 함께 natural
1M 전 별도 관문이다. 이 정정은 새 knob를 추가하지 않으며 Cycle144 READY를 유지한다.
