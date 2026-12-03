# GLIM4-P 연속 이론탐색 52차 — 문자경계 Hankel rank 불변성

작성일: 2026-08-29  
상태: `EXACT_PREDICTIVE_STATE_DIMENSION_INVARIANT__SEARCH_SPACE_NARROWED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_52
```

## 질문

canonical GLIM의 가역 prefix-free 부호가 같은 자연 문자분포의 최소 예측상태 차원을 token
표현보다 작게 만들 수 있는가?

## 정리

문자 알파벳을 `Sigma`, canonical GLIM 부호를 injective monoid map
`phi: Sigma* -> {0,1,...}*`라 하자. 문자열 확률계열을 `f(w)`라 하고, 합법 GLIM 영상에서
`g(phi(w)) = f(w)`로 둔다.

문자경계 prefix와 suffix만 인덱스로 쓰면

```text
H_g[phi(u), phi(v)] = g(phi(u) ++ phi(v))
                     = g(phi(u ++ v))
                     = f(u ++ v)
                     = H_f[u,v]
```

이다. `phi`는 문자열 집합 위 전단사이므로 두 boundary Hankel matrix는 행·열 이름만 바뀐다.

```text
rank(H_g at character boundaries) = rank(H_f)
```

weighted automaton의 최소 exact state 수가 Hankel rank와 같다는 표준 최소화 정리를 적용하면,
GLIM 가역 부호만으로 문자경계의 최소 exact predictive-state 차원은 줄지 않는다.

## 문자 내부에서는 무엇이 달라지는가

GLIM bit 중간 prefix까지 상태에 포함하면 최소 상태에는 다음 compiler 상태가 추가된다.

```text
predictive state x finite GLIM prefix decoder state
```

forced transition, legal branch, prefix 공유 때문에 lexical output 계산과 OOV 조립은 줄일 수
있다. 그러나 이는 program layer의 절약이며 문자경계의 corpus predictive-state rank 감소가
아니다.

## 근본·형식·공학 카드

- 근본 구조: prefix-free legal execution과 부분주소 공유는 실제로 사용된다.
- 형식 계약: `phi` 가역성, 경계 보존, 합법 확률질량 1을 유지한다.
- 공학 경로: forced branch와 dense lexical head 제거/압축만 가능하다.
- generic 부분: 문자경계 미래분포의 최소 상태와 동적 의미관계 전체.
- GLIM 고유분: OOV 조립, legal output, 제한모델의 parameter sharing.
- 미확인 주장: GLIM 부호가 approximate nonlinear predictor의 학습 난이도나 회로크기를 큰
  자연 질량에서 줄인다는 주장.

## 과거 계열과의 관계

10차의 `가역 부호는 의미정보를 추가하지 않는다`를 예측상태 차원까지 강화한 정리다. 새
알고리즘 후보가 아니므로 weighted automaton, spectral state, low-rank factorization을 구현하지
않는다. 그것들은 discrete latent/linear RNN/predictive quotient 계열로 환원된다.

## 새로 닫힌 잘못된 길

1. GLIM stream의 exact Hankel rank가 token stream보다 작을 것이라는 가설.
2. bit prefix를 더 많이 펼치면 corpus 의미상태 자체가 저차원이 된다는 가설.
3. weighted automaton state 수 감소를 GLIM 고유 의미압축으로 주장하는 가설.

## 남은 유일한 입구

exact state dimension은 불변이므로 GLIM-P 후보는 아래 중 하나를 직접 보여야 한다.

```text
A. 같은 approximate error에서 canonical GLIM만 더 작은 Boolean circuit로 residual update를 계산
B. open-world 문자에서 partial-address sharing이 미래관계 state의 cold-start 비용까지 감소
C. compiler 절약분을 state capacity에 재투자했을 때 matched TOKEN/SHUFFLE보다 큰 BPC 이득
```

A~C 중 어느 것도 현재 큰 자연 양성증거가 없다. 다음 탐색은 상태매질 이름이 아니라 이 세
입구의 직접 구조증거만 찾는다.

## 문헌

- Arrivault et al., `A Toolbox for the Spectral Learning of Weighted Automata`, ACML 2016.
- Rabusseau, Li, Precup, `Connecting Weighted Automata and Recurrent Neural Networks through
  Spectral Learning`, AISTATS 2019.
- Stefan Kiefer, `Notes on Equivalence and Minimization of Weighted Automata`, 2020.

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE10_CONDITIONAL_NO_GO_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE8_DISCRETE_LATENT_REDUCTION_2026-08-29.md`
- `GLIM4_PROGRAM_PREDICTIVE_INTERFACE_CONTRACT_2026-08-26.md`
- `GLIM_707_713_근본종합_2026-08-24.md`
