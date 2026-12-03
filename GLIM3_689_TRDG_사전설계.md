# GLIM3-689 TRDG 사전설계

`TRDG = Triadic Relational Delta Grammar`.

688의 11,172개 통짜 관계사건을 초·중·종 세 조건부 사건으로 정확히 분해한다.

```text
p(r_t | history)
= p(dc_t | history)
  p(dj_t | history, dc_t)
  p(dk_t | history, dc_t, dj_t)
```

독립 출력이 아니라 chain rule이라 joint 관계분포를 잃지 않는다. 현재 음절에 세
모듈러 차분을 적용하면 다음 음절도 유일하게 복원된다. 직전 관계가 있을 때는 각
단계의 조건부 표를 쓰고, 없거나 희소하면 같은 단계의 전역 삼축 문법으로 Dirichlet
backoff한다.

10M train-only 계수와 2M heldout, TRUE/빈도순 8등분 완전 SHUFFLE, 동일 smoothing을
쓴다. `SHUFFLE-TRUE >= 0.15 full BPC`일 때만 학습 가능한 causal 몸체를 만든다.
