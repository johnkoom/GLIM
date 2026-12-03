# GLIM4-02 GTRS 사전 환원·허가 감사

작성일: 2026-08-27  
판정: `OPEN_CPU_MECHANISM_GATE_ONLY__NOVELTY_AND_NATURAL_LANGUAGE_UNPROVEN`

## 구조 질문 하나

과거 실패는 `marker + source`를 한 벡터에 더해 주소-내용 결속을 잃었고, TAPES/KPS는
GLIM 작용자를 단일 latent state에만 적용했다. 이번 후보는 이미 쓰인 관계행렬의 축 자체를
이후 GLIM bit 경로가 가역적으로 운반하면, 여러 결속과 연산 순서를 고정 크기 상태에서
보존할 수 있는지만 묻는다.

후보명은 `GTRS = GLIM Transported Relation State`다.

## 여섯 식

고정 GLIM58 사건을 `e=(position, bit)`라 하고, 사건별 희소 가역작용을
`G_e`라 한다. 첫 검증에서는 각 `G_e`가 합법 한글 component 집합 위의 순열이다.

### 1. State

```text
S_t = (M_t, R_t, c_t)
M_t in R^(D_key x 68)
R_t = ordered product of GLIM-bit actions
c_t = exact GLIM grammar state
```

`68 = 19 cho + 21 jung + 28 jong`이며 상태 크기는 문맥 길이와 무관하다.

### 2. Write(a, v)

주소 `a`의 raw GLIM58에서 Boolean parity key `k(a) in {-1,+1}^D`를 직접 계산하고,
합법 음절 `v`의 세 component one-hot을 `u(v)`라 한다.

```text
M <- M + k(a) outer u(v) / D
```

주소축과 내용축이 별도이므로 `a1->v1`, `a2->v2`가 단순 합산 hidden 하나로 붕괴하지
않는다. parity lift와 outer-product 결속 자체는 HDC/VSA·fast-weight 계보다.

### 3. Compose(S_A, S_B)

한 구간이 관계행렬에 작용하는 affine map을 `F_(R,U)(M)=R(M)+U`라 하면:

```text
F_B(F_A(M)) = (R_B o R_A)(M) + R_B(U_A) + U_B
summary_B * summary_A = (R_B o R_A, R_B(U_A) + U_B)
```

순서를 보존하고 summary 크기는 raw 길이에 따라 늘지 않는다.

### 4. Read(q, S)

```text
r = k(q)^T M
p_cho = softmax(beta * r[cho])
p_jung = softmax(beta * r[jung])
p_jong = softmax(beta * r[jong])
```

질의주소가 관계행렬의 주소축을 고르고, 세 내용축은 결속된 값을 돌려준다.

### 5. Credit

학습판의 정확한 adjoint 경로는 다음이다.

```text
delta_t = d[-log P(y_t)] / d r_t
dL/dM_t += k(q_t) outer delta_t
lambda_(t-1) = G_e^T lambda_t
dL/dtheta_e = <lambda_t, (dG_e/dtheta_e) M_(t-1)>
```

가역·직교 작용이면 역운반 norm이 보존된다. 이번 한 판은 학습 전에 state algebra가
결속·순서·미관측 합성을 실제로 보존하는지 보는 oracle mechanism gate라서 `G_e`를
고정한다. 이것이 실패하면 credit 실험은 열지 않는다.

### 6. LegalOutput

```text
P(cho,jung,jong | S) = p_cho * p_jung * p_jong
```

19x21x28의 정확한 합법 한글 공동분포이며 전체 질량은 1이다. GLIM grammar에서는 같은
leaf 질량을 subtree 합으로 분배해 모든 생성 경로를 합법으로 유지할 수 있다.

## 기존 계보 환원

- `TAPES/KPS`: raw program 작용자를 한 latent vector 전이에 사용했다. 이미 쓴
  주소-내용 관계의 한 축을 미래 사건이 운반하지 않았다.
- `GRBE/PLSB`: 내용 운반은 했지만 가산 state라 역할-내용 결속을 잃었다.
- `PCBR/fast-weight`: 관계행렬·outer product는 같지만 미래 noncommutative path가 이미
  저장된 관계를 좌표운반하지 않았다.
- `SHiPPO`: 두 축 linear memory를 미래 right action으로 운반하는 가장 가까운 일반
  선행원리다. 따라서 `transported memory` 자체를 세계 최초라고 주장하지 않는다.
- finite-group VSA/HDC: parity key, 순열, 결속도 선행계보다.

이번에 검증할 새 조합은 `실행형 GLIM58 bit program -> 합법 component 순열 -> 이미 쓰인
관계축의 ordered transport -> exact legal joint output`이다. 일반 기억원리의 신규성이
아니라 GLIM compiler가 미관측 음절 연산을 per-character operator 없이 합성하는지가
소유권 문이다.

## compiler simulation 상한과 충돌 여부

문자 모델은 GLIM compiler를 내부 호출해 같은 계산을 모사할 수 있다. 그러므로 이 판이
성공해도 일반 모델 전체에 대한 점근적 우월성은 아니다. 허용되는 주장은 다음 둘뿐이다.

1. 한 bit-action bank로 학습에 없던 한글 조합의 작용자를 합성한다.
2. per-character operator control보다 open-world operator 저장·표본 수가 작다.

닫힌어휘 자연 의미이득, Transformer 우위, GPU 속도·전력 우위는 전부 별도 문제다.

## 이 한 판의 반증문

- TRUE 미관측 합성 정확도 `< 98%`면 state algebra를 폐기한다.
- `NO_TRANSPORT`, `ORDER_SWAP`, `RESET`, 주소/내용 치환이 충분히 무너지지 않으면 관계축
  운반을 썼다는 주장을 폐기한다.
- 같은 raw-code multiset의 SHUFFLE 또는 seen-only TOKEN dictionary가 미관측 조합에서
  TRUE와 같으면 GLIM compiler 소유권을 폐기한다.
- legal joint mass 오차 `> 1e-12`면 출력계약을 폐기한다.

## 문헌 경계

- SHiPPO: https://arxiv.org/abs/2607.03055
- finite-group VSA/HDC: https://arxiv.org/abs/2202.04805
- tensor role-filler binding: https://arxiv.org/abs/1810.12456

## 로컬 근거

- `GLIM4_02_GRBE_EXACT_CREDIT_CEILING_POST_AUDIT_2026-08-27.md`
- `GLIM3_700_KPS_FUSED_CUDA_판정.md`
- `GLIM3_701_TAPES_판정.md`
- `GLIM4_02_ORTHOGONAL_RELATION_STATE_PRE_EXPERIMENT_REDUCTION_2026-08-27.md`
- `GLIM4_02_COMPILER_SIMULATION_BOUND_AND_GOAL_BLOCKER_2026-08-27.md`

