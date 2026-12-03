# GLIM3-683 GTQIM 사전설계

## 이름

**GLIM Triadic Query-Conditioned Interdomain Memory (GTQIM)**

목표는 작은 구조잔차가 아니라 동일 데이터·파라미터·연산에서 표준 Transformer를
크게 이기고 4배 데이터에서도 격차를 유지하는 새 몸통이다.

## 출발 근거

GLIM43 20.26M과 GLIM44 Transformer 20.36M의 봉인 BPC는 다음이다.

| train chars | GLIM43 | Transformer | TF-GLIM |
|---:|---:|---:|---:|
| 50M | 2.9115 | 3.2560 | +0.3445 |
| 100M | 2.7814 | 3.0086 | +0.2272 |
| 200M | 2.6991 | 2.8096 | +0.1105 |
| 400M | 2.6446 | 2.6696 | +0.0250 |

GLIM의 저데이터 절편은 강하지만 격차가 사라진다. 136 Muon도 절편만 개선하고
50→100M Transformer 기울기에 `0.110 BPC` 부족했다. 따라서 optimizer, output-tail,
sidecar가 아니라 **query-selective memory body의 scaling**을 바꿔야 한다.

## 몸통

12개 memory head를 `G/C/J/T` 네 영역에 3개씩 고정 배정한다. 각 head는 key feature와
value를 시간기저 계수로 누적하고 현재 query가 그 계수를 선택해 읽는다.

```text
f_q^r(t) = l2norm(SiLU(SC(W_q^r h_t)))
f_k^r(t) = l2norm(SiLU(SC(W_k^r h_t) + a_l P_r phi_r(x_t))))
z_t^r     = [f_k^r(t), RMSNorm(W_v^r h_t)]

X_t^r = Lambda_r * X_(t-1)^r + B_r z_t^r
[U_t^r, Gamma_t^r] = Re(C_r X_t^r)
o_t^r = (f_q^r(t) U_t^(r,T)) Gamma_t^r

b_t = W_b [o_G,o_C,o_J,o_T,
           o_C*o_J,o_J*o_T,o_T*o_C]
h'_t = h_t + b_t
```

- `SC`: causal depthwise conv4
- `Lambda/B/C`: 학습되는 damped temporal basis
- `a_l=0` 초기화: TRUE/TOKEN/SHUFFLE/NO_ROLE의 step0 logits 완전 동일
- G heads: 임의 lexical relation의 탈출경로
- C/J/T heads: 초·중·종 역할별 과거를 분리 보존하고 query로 선택
- output: 기존 dense joint character softmax; factor output 금지
- 내부에서 처음부터 학습하는 token residual은 허용하되 외부 embedding/weight는 금지

총 head/state 수는 generic interdomain control과 같게 고정한다. 네 영역을 추가로 복제하지
않고 기존 12 heads를 분할하므로 구조 소유권이 공짜 추가용량이 되지 않는다.

## 대조군

| arm | 계약 |
|---|---|
| TF | 같은 H/L/FF/tokenizer/recipe의 표준 causal softmax Transformer |
| GI | 같은 GTQIM 몸통, role table 0인 generic interdomain |
| TRUE | 실제 GLIM 초·중·종 role table |
| TOKEN | 같은 cardinality/multiset의 고유 random token triple |
| SHUFFLE | train-frequency band를 보존해 GLIM tuple을 token에 재배치 |

TRUE/TOKEN/SHUFFLE/GI는 파라미터와 초기 난수, batch 순서가 같다. learned token residual도
모두 동일하다. 차이는 zero gate 뒤 고정 role table뿐이다.

## 중복 경계

- GLIM43/RWKV, 120/mLSTM: 하나의 vector/matrix state를 읽는 고정상태 몸통
- 102C: frozen body 뒤 작은 S/O query read
- 131/132: mLSTM 옆/대신 standard token attention
- 619/624/645~680: input/output/head/tail/ledger 작용
- Elementwise/KOMBO/SCRIPT: subcharacter를 입력에서 합쳐 표준 Transformer로 보냄
- Tensor Product Attention: per-token Q/K/V cache 자체의 contextual low-rank factorization
- Interdomain Attention: generic key/value temporal-basis projection과 query read

683은 generic Interdomain 자체를 발명으로 주장하지 않는다. **동일 state budget 안에서
memory heads를 G/C/J/T 영역으로 분해하고, 실제 GLIM role 주소의 temporal coefficients를
query-conditioned triadic binder로 다시 결합하는 부분**만 GLIM 가설이다. 그러므로 GI와
TOKEN/SHUFFLE를 이기지 못하면 즉시 일반 body 또는 random partition으로 판정한다.

## 실행 전 예산

- target: 약 20.36M params, T256
- TF와 각 arm parameter 차이 `<=0.5%`
- 추정 train MAC 차이 `<=5%`; 불가하면 같은 token score와 같은 GPU-hour score를 둘 다 공개
- 3060/3060Ti 동시 사용 시 seed/device를 교차해 장치 차이를 제거
- finite, future perturbation, step0, table hash, eval-window hash, provenance 필수

## 죽이는 문턱

미세이득 승격은 없다.

1. 50M 한 시드에서 `TF - TRUE >= +0.150 BPC`
2. 같은 판에서 `GI/TOKEN/SHUFFLE - TRUE >= +0.030` 각각, paired CI95 하한 > 0
3. 200M에서 `TF - TRUE >= +0.150`, 50M 격차의 50% 이상 유지
4. 50→200M TRUE 하락폭이 TF보다 작으면 즉시 FAIL; 최소 동등해야 함
5. 통과 뒤 3시드 재현, 각 시드 소유권 양수
6. token-normalized와 GPU-hour-normalized 판정이 모두 PASS

50M TF/TRUE 정식 pair가 1번을 못 넘으면 나머지 arm·인접 M/R/gate 튜닝을 금지한다.

## 문헌 경계

- Interdomain Attention: <https://arxiv.org/abs/2605.24330>
- Tensor Product Attention: <https://arxiv.org/abs/2501.06425>
- Elementwise Language Representation: <https://arxiv.org/abs/2302.13475>
- KOMBO: <https://aclanthology.org/2024.findings-acl.302/>

외부 문헌의 모델·코드·가중치·embedding은 사용하지 않는다. 식과 반례 경계만 참고하고
구현·학습은 로컬 corpus에서 scratch로 한다.
