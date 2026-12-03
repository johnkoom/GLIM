# GLIM3-688 GRDC 사전설계

`GRDC = GLIM Relational Delta Context`.

연속한 한글 음절 `x -> y`를 완성글자 쌍으로 저장하지 않고 초·중·종의 모듈러
차분으로 바꾼다.

```text
r(x,y) = ((Cy-Cx) mod 19, (Jy-Jx) mod 21, (Ty-Tx) mod 28)
```

현재 음절 `x`와 관계 `r`이 있으면 다음 음절 `y`는 유일하게 복원된다. 모델의
기본 사건은 글자가 아니라 관계이며, 이전 관계열에서 다음 관계를 예측한다.
같은 활용·음운 이동이 다른 표면 음절에서도 같은 사건으로 공유되는지가 핵심이다.

첫 관문은 모델 학습이 아닌 10M train-only KT/Dirichlet 관계 문맥 압축 감사다.
0차, 직전 관계, 직전 두 관계를 순차 backoff하고 2M heldout을 한 번 평가한다.
TRUE와 빈도순 8등분 완전 SHUFFLE은 같은 19x21x28 사건공간과 같은 smoothing을 쓴다.

```text
full-validation (SHUFFLE CE - TRUE CE) >= 0.15 BPC
```

이 관문을 넘을 때만 causal trainable GRDC 몸체를 만든다. 실패하면 관계차분 계열을
GPU에서 시험하지 않는다.
