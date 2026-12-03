# GLIM4-P/RPC 이론 gate 후 감사

작성일: 2026-08-29  

```text
RPC_SEPARATION = REFUTED_AS_NOVELTY_GATE
PRIMARY_VERDICT = BLOCKED_NO_MECHANISM
REPAIRED_FORM = BLOCKED_REPEAT
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
```

## 1. 이번 허가 범위

```text
목표:
  GLIM4-P/RPC가 기존 recurrent SPN과 다른 상태대수인지 수학적으로 가른다.

반드시 지킬 것:
  GLIM choice bit를 dense embedding으로 지우지 않는다.
  corpus-growing circuit/table을 허용하지 않는다.
  State/Write/Compose/Read/Credit/LegalOutput을 실제 연산으로 검사한다.

하면 안 되는 것:
  PC 구현, 학습, GPU 실행으로 이론 공백을 덮지 않는다.
  동적 vtree라는 이름만으로 새 알고리즘이라 판정하지 않는다.

이번에 허가된 범위:
  논문·기존 결과 대조와 종이 위 반례까지만 한다.
```

## 2. 판정에 사용한 논문 사실

### 확률회로 표현 경계

`The Expressivity Boundary of Probabilistic Circuits`는 다음을 보였다.

- structured-decomposable PC는 vtree와 맞는 dependency partition에서 강하다.
- 서로 다른 topology를 selector 아래 합치면 compact **decomposable PC**가 되지만 더는 하나의
  structured-decomposable PC가 아니다.
- 모든 목표 vtree로 polynomial-size exact restructuring을 해 주는 보편 알고리즘은
  `FP != #P` 아래 존재하지 않는다.

근거: https://arxiv.org/html/2605.12940

### restructuring 비용

`Restructuring Tractable Probabilistic Circuits`의 Theorem 3.8은 원래 hidden-state 수를 `h`,
변수 수를 `n`, target-vtree separator cardinality를 `M'`라 할 때 재구조화 회로 크기를

```text
O(n * h^(M'))
```

로 둔다. 일반 경우 `M'=n-1`도 가능해 `O(n*h^(n-1))`가 된다. 다항 또는 준다항 보장은
contiguous 등 제한된 구조에서만 나온다.

근거: https://arxiv.org/html/2411.12256v2

### recurrent 선행계열

가변 길이 sequence에 반복 template과 interface node를 쓰는 dynamic/recurrent SPN, 그리고
그 구조를 online으로 바꾸는 학습법은 이미 존재한다.

근거:

- https://proceedings.mlr.press/v52/melibari16.html
- https://proceedings.neurips.cc/paper/2018/hash/66121d1f782d29b62a286909165517bc-Abstract.html

## 3. 반례 1 — 정확한 reassociation은 예측함수를 바꾸지 않는다

RPC가 요구한 `R_V`는 같은 확률법칙을 다른 vtree로 정확히 재표현한다.

```text
R_V(Q) == Q
```

그러면 모든 다음 분기 factor `phi_b`에 대해

```text
Z(R_V(Q) * phi_b) = Z(Q * phi_b)
```

이고 legal normalization 뒤의 다음분기 확률도 같다.

따라서 reassociation 자체는 표현력이나 예측품질을 올리는 연산이 아니다. 할 수 있는 일은
후속 곱셈·주변화의 계산배치를 바꾸는 것이다. RPC의 새 예측능력은 별도의 `Write`나
근사 `Proj_K`에서 나와야 하는데, 그 메커니즘은 제안에 없었다.

## 4. 반례 2 — 현재 Write는 주소-내용 관계를 쓰지 않는다

제안식은 다음이었다.

```text
Q_(t+1) = Proj_K[Marg_old(R(Q_t * phi_theta(x_t,g_t)))]
```

`phi_theta(x_t,g_t)`는 현재 bit와 grammar state의 factor다. 여기에는

- 관계 주소 `a_t`,
- 저장할 내용 `v_t`,
- 둘을 묶는 binding,
- 미래 query와의 대응

이 없다. unary bit evidence를 곱하고 전체 circuit을 다시 정리할 뿐이다. 그러므로 이 식은
요구된 `Write(address,value)`가 아니다.

주소·내용 latent를 factor에 추가하면 두 갈래뿐이다.

1. active latent를 관계마다 남긴다: circuit scope/size가 관계 수와 함께 자라 장부가 된다.
2. 오래된 latent를 marginalize한다: 어떤 주소의 내용이었는지 사라지고 bounded belief
   compression/recurrent SPN이 된다.

## 5. 반례 3 — 현재 Read는 선택 읽기가 아니다

제안식은

```text
score(b) = log Z(Q_t * phi_theta(b,g_t))
```

로 전체 circuit의 다음분기 likelihood를 계산한다. query `q`가 과거의 특정
address-content relation을 고르는 연산이 아니다. 즉 확률추론은 있지만 선택 기억은 없다.

query factor를 추가해

```text
p(v | q, Q_t)
```

를 계산하려면 `q`와 결합된 latent relation이 앞서 state에 남아 있어야 한다. 이는 4절의
장부 성장 또는 bounded-state collision으로 돌아간다.

## 6. 반례 4 — 고정 K, 정확성, 이질 topology는 동시에 보장되지 않는다

### exact 경로

`Proj_K`를 없애면 arbitrary target vtree의 exact restructuring은 separator가 커질 때
지수 크기가 된다. 따라서 고정 `K`를 지킬 수 없다.

### bounded 경로

`Proj_K`로 강제로 줄이면

```text
S(A ++ B) = Compose(S(A),S(B))
```

의 정확 등식과 query conditional 보존이 깨진다. 어떤 관계를 버릴지 보장하는 새 invariant가
없으므로 기존 bounded sketch/RNN의 충돌 문제와 같다.

### finite topology bank 경로

유한한 여러 vtree를 selector로 고르면

```text
F(y,s) = sum_j 1[s=j] A_j(y)
```

인 기존 decomposable PC mixture다. sequence template으로 반복하면 recurrent SPN이다.
이것은 single fixed-vtree PC보다 강할 수 있지만 **가장 가까운 선행계열보다 새롭지는 않다**.

## 7. 출력 병목 근거도 GLIM branch에서는 사라진다

최신 PC 논문의 probability-space output bottleneck은 큰 vocabulary 분포를 적은 basis의 convex
hull로 나타낼 때 생긴다. GLIM-C의 한 choice state 출력은 Bernoulli 두 분기다.

```text
p(1) in [0,1]
```

두 극점 `delta_0`, `delta_1`의 convex mixture만으로 모든 Bernoulli 분포를 표현할 수 있다.
따라서 큰 vocabulary에서 나온 output bottleneck을 binary GLIM branch의 핵심 개선 근거로
옮길 수 없다.

또 `log Z`를 softmax하는 현재 RPC 식은 기존 확률을 다시 정규화할 뿐, 논문의 unconstrained
logit head가 아니다. 논문의 Logit-HMM식 수리를 쓰면 latent posterior vector와 dense linear
head가 들어와 현재 무벡터 방향과 충돌한다.

## 8. 여섯 메커니즘 최종 감사

| 항목 | 판정 | 이유 |
|---|---|---|
| State | 부분 | bounded PC belief state는 정의되지만 기존 recurrent PC 계열 |
| Write(address,value) | 실패 | 현재 bit factor에는 주소·내용·binding이 없음 |
| Compose | 실패 | exact는 크기폭발, `Proj_K`는 합성등식 파괴 |
| Read(query,state) | 실패 | global partition score이지 선택 query가 아님 |
| Credit | 부분 | likelihood flow는 가능하지만 잃은 binding을 복구하지 못함 |
| LegalOutput | 통과 | GLIM-C grammar가 제공 |

세 핵심 항목이 비었으므로 `BLOCKED_NO_MECHANISM`이다.

## 9. 실패사 환원 카드

```text
새 핵심 연산:
  bounded vtree reassociation + probabilistic circuit conditioning.

가장 가까운 과거/선행 계열:
  dynamic/recurrent SPN, online SPN structure learning,
  decomposable PC mixture, vtree restructuring.

같은 상태 불변량:
  고정 interface의 bounded probabilistic belief state.

실패 원인:
  relation binding/query 부재.
  exact restructuring의 size growth.
  bounded projection의 정보충돌.

비동형 차이:
  없음. 구조회전은 함수불변 compiler 연산이다.

코드 전 반례:
  R_V(Q)=Q이면 모든 exact branch conditional이 같고,
  topology selector를 추가하면 known decomposable/recurrent PC로 컴파일된다.
```

## 10. 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM bit는 literal로 보존되지만 grammar interface 이상의 인과역할은 없다.

형식 계약:
  LegalOutput은 통과. 정확 bounded Compose와 selective Read는 실패.

공학 경로:
  general restructure는 지수 가능, 제한구조도 준다항 가능이라 우위 경로 없음.

generic 부분:
  probabilistic filtering, topology mixture, circuit structure learning 전부 generic.

GLIM 고유분:
  legal choice execution뿐. 새 predictive-state 소유분 없음.
```

## 11. 최종 판정

```text
판정: BLOCKED_NO_MECHANISM

수리판 판정:
  address/query latent 추가 -> 장부 또는 recurrent SPN
  finite topology selector   -> decomposable PC mixture
  dense logit head           -> vector predictor
  따라서 BLOCKED_REPEAT

실행하지 않은 것:
  코드, smoke, 학습, GPU, 파라미터 튜닝 전부 없음.

다음 행동:
  RPC를 닫는다. RPC 폭·K·vtree 수·Proj_K를 조정하지 않는다.
  새 상태 불변량이 생기기 전에는 GLIM4-P 실험을 열지 않는다.
```
