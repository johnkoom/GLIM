# GLIM4-P 연속 이론탐색 2차 후보 환원

작성일: 2026-08-29  
상태: `CYCLE_2_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_2
ACTIVE_GOAL = CONTINUE
```

## 고정 판정 기준

후보는 GLIM choice bit를 실제 피연산자로 보존하면서 `State / Write / Compose / Read /
Credit / LegalOutput`을 모두 닫아야 한다. 이름만 다른 RNN, SSM, fast-weight, HDC/VSA,
finite table, cache 또는 ledger로 환원되면 폐기한다. `NO_NEW_HYPOTHESIS`는 해당 주기의
코드·학습·GPU만 막으며 활성 GOAL을 끝내지 않는다.

## 후보 A — Typed Wreath Relation Machine

출발 근거: *Algebraic Decomposition Theory for Transformer Length Generalization*은 특정
regular-language 길이 일반화 계열을 정수들의 반복 typed wreath product로 특징화한다.
이는 순서 있는 이산 상태를 정확히 합성하는 도구이지 임의 관계기억 정리는 아니다.

기호: `z_i`는 i번째 정수/유한 제어 상태, `a_t`는 GLIM choice event, `F_i`는 하위
상태에 조건화된 삼각 전이, `M_A`는 구간 A의 전이작용이다.

```text
State:
  S_t = (g_t, z_1, ..., z_L)

Write(a_t):
  z'_1 = z_1 + F_1(a_t)
  z'_i = z_i + F_i(a_t, z_1, ..., z_(i-1))

Compose(A, B):
  M_(A o B) = M_B o M_A

Read(b):
  score(b) = H_b(g_t, z_1, ..., z_L)

Credit:
  d[-log p(b_t | S_t)] / d(F_i, H_b)

LegalOutput:
  b in Legal(g_t)
```

환원·반례:

- `Compose`는 실제로 닫히지만 `Write`는 address와 content를 따로 결속하지 않는다.
- 임의 `key -> value`를 선택 읽기하려면 각 key별 fiber 함수/레지스터가 필요하며 이것은
  finite table 또는 slot bank다.
- 고정 `L`과 유한 정밀도에서는 서로 다른 관계집합이 같은 상태로 충돌한다.
- 무한 정밀도 정수를 허용하면 기억량이 정수의 비트길이로 이동할 뿐 고정 메모리가 아니다.
- 언어 membership용 cascade를 next-symbol 의미기억으로 부르는 것은 KPS/TAPES/automaton
  계열의 재명명이다.

판정: `BLOCKED_NO_BINDING__WREATH_COMPOSE_IS_NOT_RELATIONAL_WRITE`.

## 후보 B — FOAM Phasor Factor Relation Machine

출발 근거: FOAM은 fixed codebook의 phasor vector들을 결속한 합성표현에서 인자를
continuous-time oscillator dynamics로 복원한다. 큰 조합공간의 factorization 능력은
보이지만 온라인 임의 주소-내용 쓰기를 보인 것은 아니다.

기호: `C_j`는 학습/고정 codebook, `x_j`는 phasor state, `p`는 bound composite,
`Pi_C`는 codebook cleanup projection이다.

```text
State:
  S = (x_1, ..., x_m; C_1, ..., C_m)

Write(observation):
  p = product_j c_(j,k_j)          # 주어진 인자들의 결속

Compose(A, B):
  p_(A o B) = p_A * p_B            # phasor elementwise binding

Read(factor j):
  x_j <- oscillator_flow(Pi_(C_j)(p * product_(r != j) conj(x_r)))

Credit:
  factorization energy/dynamics; 자연 next-bit 관계 write credit는 미정의

LegalOutput:
  외부 GLIM-C legal branch mask 필요
```

환원·반례:

- 후보의 variable/value 집합은 codebook weight에 미리 저장되어 있다.
- 새 문맥의 임의 `key -> value`를 state에 추가하는 `Write`가 없다.
- 여러 동적 관계를 저장하려면 composite들을 superpose하거나 별도 항목으로 쌓아야 하며
  각각 HDC/VSA 간섭 또는 ledger로 돌아간다.
- GLIM bit를 phasor coordinate로 바꾸면 기본 GOAL의 bit-lineage가 입력단에서 사라진다.

판정: `BLOCKED_REPEAT__HDC_VSA_WITHOUT_DYNAMIC_WRITE`.

## 후보 C — Fixed-Point Branch RNN

출발 근거: *Fixed-Point RNNs*는 diagonal recurrence의 깊이 반복으로 dense linear RNN의
고정점을 계산하고 state-tracking 표현력을 높인다.

```text
State:
  h* = fixedpoint_h f_theta(x_(1:t), h),  h* in R^(t x d)

Write(a_t):
  h*_t = A_t h*_(t-1) + B_t E(a_t)

Compose(A, B):
  (A_B, b_B) o (A_A, b_A) = (A_B A_A, A_B b_A + b_B)

Read(b):
  score(b) = w_b^T h*_t

Credit:
  implicit/fixed-point differentiation of next-symbol NLL

LegalOutput:
  외부 GLIM-C mask
```

환원·반례:

- `E(a_t)`에서 GLIM bit는 dense coordinate로 투영되어 소실된다.
- 고정점 계산은 dense RNN을 구현하는 방법이며 새 비트-native 상태대수가 아니다.
- matrix hidden state를 쓰면 fast-weight/linear-attention 계열, vector state를 쓰면 generic
  RNN 계열이다.
- GLIM legal mask는 출력 제약일 뿐 일반 관계기억의 `Write/Read`를 바꾸지 않는다.

판정: `BLOCKED_REPEAT__IMPLICIT_DENSE_RNN`.

## 2차 결론

```text
Typed wreath  : exact Compose는 있으나 address-content Write/Read가 없다.
FOAM          : factor Read는 있으나 online dynamic relational Write가 없다.
Fixed-point RNN: state tracking은 있으나 dense vector RNN으로 환원된다.
```

세 후보 모두 `READY_FOR_APPROVAL`이 아니다. 이 판정은 활성 GOAL의 종료가 아니다.
다음 주기는 로컬의 검증된 MTT triadic success와 외부의 triple-interaction memory를 결합할 때
표준 tensor fast-weight가 아닌 새 causal invariant가 실제로 생기는지 환원한다.

## 근거

- https://arxiv.org/abs/2608.13433
- https://openreview.net/forum?id=KT8y9pFgJE
- https://iclr.cc/virtual/2025/33183
- `GLIM3_678_MTT_4X3_판정.md`
- `GLIM3_700_KPS_FUSED_CUDA_AUDIT.json`
- `GLIM3_701_PRIMITIVE_COMPILER_FUSED_CUDA_AUDIT.json`
- `GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md`
