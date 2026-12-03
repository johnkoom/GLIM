# GLIM3 628 판정 - Cayley 준동형 상대연산

## 최종 판정

`GLIM3_628_PARK_GLIM_FIXED_OPERATOR_BASIS_SIGNAL`

대박은 아니다. 그러나 **학습 가능한 어휘표를 제거하고 GLIM 비트를 고정 연산자로 강제했을 때 true GLIM이 빈도대 보존 행 셔플을 3시드 모두 이겼다.** 앞선 거리·위상·기억 실험과 달리 GLIM 소유권이 재현됐다.

단, ordered 비트열과 비가환 Cayley 곱 자체의 우위는 검출되지 않았다. 살아난 것은 넓게 말해 `GLIM 구조를 학습 불가능한 고정 joint-output basis로 만든 것`이고, 정확한 자유 모노이드 수학이 범인이라고 말할 단계는 아니다.

## 알고리즘

GLIM의 초·중·종 가변길이 payload를 비트 단어 `w`로 보고, 두 고정 비가환 `SO(d)` 생성자의 곱으로 보낸다.

```text
rho(uv) = rho(u) rho(v)
rho(ㅘ) = rho(ㅗ) rho(ㅏ)
```

문맥이 만드는 두 벡터와 현재·후보 글자의 상대 작용으로 전체 음절 logit 잔차를 한 번에 계산한다.

```text
delta logit_t(y) = s * q(h_t)^T rho(x_t)^T rho(y) v(h_t)
```

- 학습 가능한 vocab table 없음
- 후보별 bias/output row 없음
- 16,385개 학습 파라미터만 사용
- B/C/D는 step 0에서 frozen-101과 정확히 동일

## 네 팔

```text
A = frozen GLIM3-101
B = true GLIM payload의 ordered 고정 연산자
C = 빈도대 보존 shuffled GLIM frame의 동일 연산자
D = true GLIM이지만 역할별 비트열을 정렬한 orderless 연산자
```

## 3시드 결과

양수는 B가 해당 팔보다 좋은 BPC 차이다.

| 지표 | seed 1 | seed 2 | seed 3 | 평균 ± 표준편차 |
|---|---:|---:|---:|---:|
| A-B 총이득 | +0.02614 | +0.02219 | +0.02716 | **+0.02516 ± 0.00263** |
| C-B GLIM 소유권 | +0.00976 | +0.00815 | +0.01253 | **+0.01014 ± 0.00222** |
| D-B ordered/noncommutative 소유권 | -0.00021 | +0.00143 | +0.00185 | **+0.00102 ± 0.00109** |

각 시드의 `C-B` paired-window 95% CI도 모두 0 위였다.

```text
seed 1: [+0.00377, +0.01575]
seed 2: [+0.00148, +0.01450]
seed 3: [+0.00691, +0.01794]
```

3시드 평균의 단순 t-interval도 약 `[+0.0046, +0.0157]`이다. 표본이 세 개뿐이므로 본선 증명은 아니지만 우연한 단일시드 역전으로 보기는 어렵다.

## 수학 자기검사

- 모노이드 준동형 최대오차 `2.22e-16`
- `ㅘ = ㅗ + ㅏ` 연산자 합성오차 `1.94e-16`
- 생성자 commutator `0.0098~0.3130`
- 직교성 최대오차 `1.79e-7`
- true/shuffle 연산자 행 변경률 `100%`
- B와 C는 각각 2,560/2,560 고유 연산자
- trainable vocab axis 없음

## 정직한 해석

1. **범인 가설은 지지됐다.** GLIM 뒤에 학습 가능한 어휘 재매핑을 두지 않자 true-vs-shuffle 차이가 처음으로 안정적으로 나타났다.
2. **비트 순서 준동형은 아직 무죄다.** D와 B가 사실상 같아서 ordered 비트열·비가환성의 추가 기여는 입증되지 않았다.
3. 현재 살아난 최소 핵심은 `초/중/종 역할과 payload 통계를 보존하는 고정 저차원 joint-output basis`일 가능성이 크다.
4. 다음 629는 full Cayley를 키우는 실험이 아니라 `full ordered / role-count / length-only` 3팔 절제시험이어야 한다. 그래야 무엇이 실제 소유자인지 확정된다.

## 파일

- `GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_LOCAL.py`
- `GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_LOCAL.json`
- `GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_SEED2.json`
- `GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_SEED3.json`

