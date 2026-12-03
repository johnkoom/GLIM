# GLIM4-P/RPC raw-character toy 고정 정답표

날짜: 2026-08-31  
상태: `LOCKED_BEFORE_CODE__SUPERSEDES_ABSTRACT_BOUNDARY_FOR_NATURAL_ADAPTER`

## 범위

이 정답표는 `GLIM4_P_RPC_RAW_CHARACTER_SEMANTICS_2026-08-31.md`의 OUTSIDE/INSIDE mode와
실제 비한글 separator 분해를 검사한다. 이전 abstract BOUNDARY 정답표는 latent-mixture 대수의
선행검사로 유지하지만 자연 adapter의 권위 gate는 이 문서다.

## actual GLIM programs

```text
가 = 10010010110100111100000                       (23 bits)
나 = 10010011100100111100000                       (23 bits)
다 = 1001101011100100111100000                     (25 bits)
라 = 10101010111011100100111100000                 (29 bits)
```

## relation distribution at word onset

```text
pi(가)=0.30, pi(가다)=0.25, pi(나)=0.20, pi(나다)=0.15, pi(ESC)=0.10
```

## GLIM4-01 toy q distributions

```text
OUTSIDE root:
  Hangul: 가 0.40, 나 0.30, 다 0.20       Q_H=0.90
  non-Hangul: SPACE 0.06, COMMA 0.03, PERIOD 0.01  Q_N=0.10

INSIDE after 가:
  Hangul: 다 0.30, 라 0.20                Q_H=0.50
  non-Hangul: SPACE 0.30, COMMA 0.15, PERIOD 0.05  Q_N=0.50

INSIDE after 가다:
  Hangul: 라 0.30                          Q_H=0.30
  non-Hangul: SPACE 0.40, COMMA 0.20, PERIOD 0.10  Q_N=0.70

INSIDE after 가라:
  non-Hangul: SPACE 1.00                   Q_N=1.00
```

각 q 행의 합은 1이다.

## OUTSIDE 기대값

```text
P(가)     = 0.90*0.55 + 0.10*0.40 = 0.535
P(나)     = 0.90*0.35 + 0.10*0.30 = 0.345
P(다)     = 0.90*0.00 + 0.10*0.20 = 0.020
P(SPACE)  = 0.060
P(COMMA)  = 0.030
P(PERIOD) = 0.010
sum       = 1.000
```

`가` 관측 뒤의 branch mass는 다음과 같다.

```text
A(가) = 0.90*0.55 = 0.495
B(가) = 0.10*0.40 = 0.040
Z(가) = 0.535
```

## prefix `가` 기대값

분자는 다음과 같다.

```text
다:      0.90*0.25 + 0.040*0.30 = 0.237
라:      0.00      + 0.040*0.20 = 0.008
SPACE:   0.90*0.30*(0.30/0.50) + 0.040*0.30 = 0.174
COMMA:   0.90*0.30*(0.15/0.50) + 0.040*0.15 = 0.087
PERIOD:  0.90*0.30*(0.05/0.50) + 0.040*0.05 = 0.029
sum numerator = 0.535 = Z(가)
```

고정 조건부 확률:

```text
P(다|가)      = 0.4429906542056075
P(라|가)      = 0.0149532710280374
P(SPACE|가)  = 0.3252336448598131
P(COMMA|가)  = 0.1626168224299065
P(PERIOD|가) = 0.0542056074766355
sum           = 1.0
```

## 경로곱 기대값

### known prefix word `가 `

```text
sequential = 0.535 * (0.174/0.535) = 0.174

direct known = 0.90*0.30*(0.30/0.50) = 0.162
direct ESC   = 0.10*0.40*0.30        = 0.012
direct total = 0.174
```

### known longer word `가다 `

```text
Z(가다) = 0.237
SPACE numerator
  = 0.90*0.25*(0.40/0.70) + 0.10*0.40*0.30*0.40
  = 0.1333714285714286

P(SPACE|가다) = 0.5627486437613021
sequential path = 0.1333714285714286
direct mixture  = 0.1333714285714286
```

### OOV `가라 `

```text
known contribution = 0
sequential path = 0.535*(0.008/0.535)*1.0 = 0.008
direct ESC     = 0.10*0.40*0.20*1.0 = 0.008
```

## 반드시 실패할 반례

1. word onset에서 `Q_H`를 곱하지 않으면 root mass 합이 `1.09`가 된다.
2. known terminal separator에 `q(s)`만 곱하고 `/Q_N`을 하지 않으면 prefix mass를 잃는다.
3. separator에서 `Q_N`과 `q(s)`를 둘 다 곱하면 boundary 비용을 이중계산한다.
4. `가` 뒤에도 root q를 재사용하면 `가 ` direct mass가 정답 `0.174`와 달라진다.
5. prefix마다 ESC prior를 reset하면 sequential/direct 경로곱이 달라진다.

## 고정 gate

```text
actual GLIM program exact match
각 q distribution sum error <= 1e-12
OUTSIDE full distribution sum error <= 1e-12
모든 INSIDE prefix full distribution sum error <= 1e-12
세 sequential/direct path error <= 1e-12
OOV known contribution == 0
다섯 wrong implementations 각각 지정 불변량 실패
q_state가 실제 raw character마다 정확히 한 번 전진
```

