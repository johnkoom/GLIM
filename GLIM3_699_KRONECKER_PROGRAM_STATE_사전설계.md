# GLIM3 699 — Kronecker Program State 사전설계

`KPS = Kronecker Program State`.

히든 한 lane을 평평한 벡터가 아니라 `n×n×n` 상태텐서로 둔다. GLIM 초·중·종의
가변길이 원시 비트열은 각각 자기 축의 비가환 행렬 프로그램을 조립한다.

```text
A(c) = Gc[b_m] ... Gc[b_1]
B(j) = Gj[b_m] ... Gj[b_1]
C(t) = Gt[b_m] ... Gt[b_1]

S_k = S ×1 A(c) ×2 B(j) ×3 C(t)
vec(S_k) = (A(c) ⊗ B(j) ⊗ C(t)) vec(S)
```

11,172개 음절 전이를 직접 저장하지 않고 역할별 bit-generator 여섯 개로 조립한다.
큰 `n³×n³` 전이를 만들지 않고 세 번의 mode product만 실행한다.

## 기존 실패와의 경계

- 619: 입력 rank lift가 아니라 매 시점 recurrent 상태전이 자체다.
- 687: 고정 code가 dense 벡터 channel을 gate하지 않는다. 상태공간 자체가 3축이다.
- 692: 초·중·종 프로그램을 같은 4차원 벡터에 연속 적용하지 않는다. 독립 tensor
  mode에 적용해 조립용량이 `n³`으로 곱해진다.
- 693: 68개 FFT bank를 만든 뒤 더하지 않는다. 작은 축연산 세 번으로 joint 상태를
  직접 갱신한다.
- 696: 관측 successor 장부가 아니다.

## 대조군

- `GI`: 역할 프로그램을 identity로 고정
- `TRUE`: canonical GLIM 원시 비트열
- `TOKEN`: 같은 길이/용량의 token별 고정 무작위 프로그램
- `SHUFFLE`: 빈도대 보존 GLIM frame row 완전 셔플
- `TF`: 동일 parameter/학습토큰 Transformer

모든 KPS 팔은 raw GLIM58 입력, joint softmax, 같은 bit-generator 수와 초기값을 쓴다.
generator residual을 0에서 시작해 step0 logits를 동일하게 한다.

## 순서

699는 CPU 수학·연산 감사만 한다. 명시적 Kronecker 동일성, bit-order 비가환성,
11,172 조립주소, frame multiset, step0, 연산비가 통과할 때만 700 구현을 연다.

