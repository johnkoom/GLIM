# GLIM4-P/CBPD 사전 환원 감사

작성일: 2026-08-29  
후보명: **CBPD — Causal Bit-Proof DAG**  
판정: `THEORY_GATE_PASS__NOVELTY_UNVERIFIED__EXPERIMENT_REQUIRES_FRESH_APPROVAL`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
```

## 1. 수정된 목표 경계

이번 목표의 `비트 비소실`은 배열 자체를 금지한다는 뜻이 아니다.

1. 관측된 GLIM choice bit가 dense embedding 하나로 치환되어 사라지면 안 된다.
2. 입력 bit에서 다음 합법 branch score까지 실제 인과경로를 추적할 수 있어야 한다.
3. corpus의 context마다 영속 row를 추가하는 suffix ledger/table은 금지한다.
4. **한 실행 문맥 안에서만** 증가하고 문맥 종료 때 버리는 `O(T)` working memory는 허용한다.
5. GLIM 자형 bit를 주제·목적어 같은 의미주소로 선험 가정하지 않는다.
6. GLIM-C는 가역 compile/parse와 합법출력, GLIM-P는 일반 예측관계만 소유한다.

이 경계 변경 때문에 과거의 `고정상태 아니면 전부 장부` 판정은 그대로 적용하지 않는다.
corpus-growing model memory와 bounded-context working memory를 구분한다.

## 2. 성공 원인에서 가져온 조건

- RWKV/xLSTM 성공 원인: 문맥에서 관계를 학습하고, 현재 query가 필요한 과거만 읽었다.
- PCBR 합성 성공 원인: 주소와 내용을 anonymous sum이 아니라 분리된 결속으로 보존했다.
- GAST 합성 성공 원인: raw GLIM attribute가 실행 가능한 상태 객체로 남았다.
- GLIM 고유 성공 원인: prefix-free 가역 조립, 강제전이, legal joint output, 미관측 조합.

따라서 새 후보는 `관계 보존 + query 선택 + next-loss credit + legal output`을 한 대수에
동시에 넣어야 한다.

## 3. 후보 셋 환원

### 후보 A — 유한체 다항 관계기억

```text
Write(k,v):  P(k) = v가 되도록 보간계수 갱신
Read(q):     P(q)
```

- `n`개의 임의 key-value를 정확히 보존하려면 계수 정보량도 `Omega(n log |V|)`다.
- 다항계수는 table row를 다른 좌표로 재부호화한 것이며 자연 관계 일반화가 생기지 않는다.
- 충돌을 허용하면 기존 sketch/VSA, 정확성을 유지하면 ledger다.

판정: `BLOCKED_REPEAT`.

### 후보 B — 가역 Boolean 회로 tape

```text
State: 입력 bit와 ancilla를 보존하는 reversible gate circuit
Read:  query wave 또는 output gate
```

- 가역성은 bit 보존은 해결하지만 어떤 과거 관계를 읽을지는 해결하지 않는다.
- 고정 격자로 압축하면 reversible binary RNN, 공명으로 읽으면 HDC/VSA다.
- 전체 실행회로를 남길 수는 있지만 관계 edge와 query 규칙이 없으면 단순 bit tape다.

판정: `BLOCKED_NO_MECHANISM`.

### 후보 C — CBPD

관측 bit occurrence를 지우지 않는 leaf로 만들고, 학습된 causal relation rule이 leaf들을
명시적 hyperedge로 결속한다. 다음 bit 후보는 이 DAG에서 자신을 결론으로 갖는 proof의
질량만 읽는다.

판정: `THEORY_GATE_PASS`.

## 4. CBPD 상태대수

### 4.1 기호

- `L_t`: 시점 `t`까지 실행된 GLIM choice literal leaf 집합.
- leaf `l=(time, phase, bit_index, bit_value, code_boundary)`.
- `R_theta`: 고정 개수의 학습 가능한 causal rule template.
- `E_t`: rule instance인 ordered hyperedge 집합.
- `G_t=(L_t,E_t)`: 현재 문맥의 acyclic proof graph.
- `g_t`: GLIM-C의 현재 합법 grammar state.
- `Sat_R`: 가능한 rule instance를 더하는 causal saturation closure.
- `Legal(g_t)`: 현재 GLIM-C에서 허용된 다음 choice bit.

rule은 자형을 의미 label로 선언하지 않는다. 입력으로 허용되는 것은 literal 값, phase,
경계, 상대순서·거리, 이미 증명된 **학습 latent relation type**뿐이다. latent type은 유한한
이산 기호이며 dense hidden vector가 아니다.

### 4.1.1 고정 rule 언어

`학습된 규칙`을 미정 블랙박스로 두지 않는다. 허용 rule은 아래 세 skeleton뿐이다.

```text
Bind_r(u,v) <- Match_a(u), Match_b(v), OrderBucket(u,v)=d

Join_r(u,w) <- Bind_s(u,v), Bind_q(v,w)

Predict_b(t) <- Query_a(t,u), Bind_r(u,v),
                PayloadBit(v, phase(t), bit_index(t))=b
```

- `u,v,w`는 현재 context 안의 occurrence ID다.
- occurrence node는 한 글자의 raw GLIM leaf 전부를 자식으로 갖는 structural wrapper다.
- `Match`와 `Query`는 raw bit-position/value, GLIM phase, code boundary, 상대거리 bucket의
  Boolean conjunction이다.
- conjunction의 bit mask는 원본 bit를 선택할 뿐 새 dense 좌표를 만들지 않는다.
- full codeword를 전부 고정하는 lexical exception conjunction은 금지한다.
- `Bind`는 ordered pair를, `Join`은 공유 occurrence ID를 통한 2-hop 합성을, `Predict`는
  현재 합법 choice와 payload leaf의 직접 일치를 담당한다.

구조학습도 고정한다. 각 conjunction literal은 include/exclude 이산 상태를 갖는다. train
fold에서 literal 하나의 toggle 전후 `NLL + lambda * description_length`를 정확히 다시
계산해 감소하는 toggle만 채택한다. rule weight는 같은 proof DAG의 conditional NLL로
학습한다. 따라서 외부 neural controller나 이름뿐인 `learned relation`을 숨길 자리가 없다.

### 4.2 State

```text
S_t = (G_t, g_t)
G_t = (L_t, E_t)
```

`L_t`는 현재 context window의 raw GLIM bit occurrence를 정확히 보존한다. window 밖 leaf와
그 leaf에만 의존하는 edge는 함께 제거한다. 저장량은 corpus 길이가 아니라 활성 context
길이에만 비례한다.

### 4.3 Write(address, value)

새 GLIM bit `x_t`가 들어오면 leaf를 추가하고 causal rule을 포화한다.

```text
l_t       = Literal(time=t, phase, bit_index, value=x_t)
L_(t+1)   = L_t union {l_t}
E_(t+1)   = Sat_R(L_(t+1), E_t)
```

각 hyperedge는 ordered child node ID와 relation type을 저장한다.

```text
e = (relation_type, child_id_1, ..., child_id_k -> head_id)
```

따라서 같은 값들의 합이라도 `(address A, value v)`와 `(address B, value v)`는 node ID tuple이
다르며 충돌하지 않는다. 이것이 RPC에 없던 실제 `Write(address,value)`다.

### 4.4 Compose

두 연속 구간 `A,B`의 graph를 시간 offset과 함께 합친 뒤 cross-boundary rule을 포화한다.

```text
Compose(G_A, G_B) = Sat_R(G_A disjoint_union Shift(G_B))
```

rule이 과거에서 미래로만 향하고 `Sat_R`가 monotone·idempotent closure이면,

```text
Compose(Compose(A,B),C) ~= Compose(A,Compose(B,C))
```

가 node renaming을 제외하고 성립한다. 이 결합법칙은 구현 self-test에서 전수 확인한다.
top-k pruning을 넣으면 결합법칙이 깨질 수 있으므로 첫 mechanism gate에서는 금지한다.

### 4.5 Read(query, state)

각 합법 다음 bit `b`를 가상 conclusion literal로 붙이고, `b`를 증명하는 모든 acyclic
proof의 질량을 log semiring에서 합친다.

```text
Z_b = sum_(p in Proofs(b | G_t,g_t)) product_(e in p) exp(theta_type(e))
p(b | S_t) = Z_b / sum_(c in Legal(g_t)) Z_c
```

position similarity, Q/K projection, top-k attention을 사용하지 않는다. query는 현재 grammar
state와 가상 next literal이며, read는 그 literal로 끝나는 proof 조건화다.

### 4.6 Credit

학습목표는 모든 자연 next-choice의 conditional NLL이다.

```text
loss_t = -log Z_(observed) + log sum_(c in Legal(g_t)) Z_c
```

inside/outside 값으로 각 rule instance의 posterior expected use를 계산하면 rule weight에
정확한 credit가 간다. rule structure split/merge는 train fold의 MDL 개선으로만 허용하고
calibration/test에서 고정한다. 외부 parser, teacher, pretrained model은 금지한다.

구체적으로 weight credit는 관측 branch proof의 expected rule count와 전체 legal branch
proof의 expected rule count 차이다.

```text
d loss_t / d theta_r
  = E_[all legal proofs][count_r] - E_[observed-branch proofs][count_r]
```

structure credit는 위 손실에 description-length penalty를 더한 단일-literal toggle의
counterfactual 차이다. exact 계산이 너무 비싸다는 이유로 hidden MLP selector로 바꾸면
후보를 폐기한다.

### 4.7 LegalOutput

- 후보 `b`는 항상 `Legal(g_t)` 안에 있어야 한다.
- 강제전이는 확률 `1`이다.
- 한 글자의 확률은 GLIM-C choice chain의 곱이며 illegal mass는 정확히 `0`이다.
- persistent predictive state는 글자경계에서 한 번만 전진하고, GLIM-C 내부 choice clock과
  섞지 않는다.

## 5. 비트 비소실 불변량

확률값과 별도로 provenance polynomial을 함께 계산한다. leaf마다 형식변수 `X_l`을 붙인다.

```text
Prov(proof p) = product_(l used by p) X_l
Prov(b)       = sum_(p proves b) Prov(p)
```

통과조건은 다음이다.

1. `Leaves(G_t)`가 입력 prefix의 GLIM bit occurrence multiset과 정확히 같다.
2. nonlocal gain을 낸 모든 output proof에 실제 과거 leaf까지의 경로가 있다.
3. 그 leaf를 삭제·flip하면 해당 proof monomial이 사라진다.
4. provenance만 남기고 확률계산이 leaf를 무시하는 sidecar는 통과하지 못한다.

즉 `추적 가능`뿐 아니라 counterfactual하게 사용돼야 한다.

## 6. 과거 실패계열과의 비동형 차이

| 과거 계열 | 막힌 원인 | CBPD 차이 |
|---|---|---|
| GRBE/SNN additive state | marker-content 결속 소실 | ordered node-ID hyperedge가 결속 원시단위 |
| PCBR | 고정 cell·인공 postfix 주소 | 고정 semantic address 없이 relation proof를 학습 |
| GAST | LIFO와 GLIM phase를 자연 의미제어로 가정 | 비-LIFO DAG, phase 의미가정 없음 |
| XNOR/Boolean attention | projected Q/K similarity와 top-k | exact rule unification과 proof conditioning |
| CTW/PPM/suffix ledger | corpus context별 영속 row | graph는 현재 context만, weights는 공유 rule뿐 |
| RPC | old latent marginalization으로 binding 소실 | context leaf와 edge를 query 종료까지 보존 |
| KPS/TAPES/fast-weight | relation을 dense/tensor state에 superpose | relation occurrence가 별도 graph edge |

CBPD는 `tape/graph working memory`라는 일반 계열 자체를 세계 최초라고 주장하지 않는다.
weighted deduction, TensorLog, DeepProbLog, temporal Datalog, probabilistic circuit의 부품도
기존이다. 새 연구점은 아래 결합이다.

```text
raw GLIM choice literals
+ corpus-independent learned causal rule bank
+ per-context explicit relation proof DAG
+ exact provenance/inside-outside credit
+ GLIM-C legal branch readout
```

선행기술 조사가 끝나기 전 novelty는 `UNVERIFIED`다.

## 7. 논문에서 가져온 것과 경고

- TensorLog: clause를 factor graph로 compile하고 belief propagation을 미분 가능하게 만들 수
  있다. <https://arxiv.org/abs/1605.06523>
- DeepProbLog: probabilistic logic program의 학습 가능성을 보였다.
  <https://arxiv.org/abs/1805.10872>
- weighted deduction/semiring parsing: proof forest의 inside 값과 다양한 weight algebra를
  한 계산틀로 다룬다. <https://aclanthology.org/W19-3108/>
- efficient outside computation: 모든 semiring에서 outside가 자동으로 싸지는 않음을 경고한다.
  <https://aclanthology.org/2020.cl-4.2/>
- Neural Datalog Through Time: temporal facts와 provenance 기반 예측은 기존이며, 그 모델은
  사실마다 neural vector state를 사용한다. CBPD는 vector state를 가져오지 않는다.
  <https://arxiv.org/abs/2006.16723>
- exact latent syntax marginalization이 vanilla RNN LM을 이기지 못한 결과가 있다. 따라서
  `proof graph라서 자연 BPC가 좋아진다`는 주장은 금지한다.
  <https://aclanthology.org/N18-1086/>

## 8. 현재 남은 위험

1. rule 후보를 넓히면 proof/edge 수가 `O(T^2 R)` 이상으로 폭발할 수 있다.
2. rule을 작게 두면 자연 적용질량이 GAST처럼 거의 0일 수 있다.
3. full-code literal을 과도하게 쓰면 bounded lexical table을 rule 이름으로 숨길 수 있다.
4. irregular DAG는 RTX에서 dense Transformer보다 느릴 가능성이 크다.
5. 일반 weighted logic program 선행계열과 특허·논문 novelty가 겹칠 수 있다.

이 위험들은 이름으로 해결하지 않고 사전등록 gate로 죽인다.

## 9. 이론 즉사 조건

다음 중 하나면 구현 전에 폐기한다.

1. `Write` edge가 child occurrence ID를 보존하지 않아 두 binding이 collision한다.
2. `Read`가 proof 조건화가 아니라 similarity/top-k 또는 hidden vector read로 바뀐다.
3. graph나 rule row가 corpus가 늘 때 영속 증가한다.
4. Compose 결합법칙이 exact mechanism self-test에서 깨진다.
5. nonlocal gain proof의 raw leaf provenance가 100%가 아니다.
6. 자연 1M gate에서 proof gain, 적용질량, counterfactual ownership이 동시에 안 나온다.

## 10. 판정

```text
맞음:
  고정상태 압축을 버리고 bounded-context proof graph를 허용하면 RPC의 binding 소실을 피할 수 있다.
  CBPD는 State/Write/Compose/Read/Credit/LegalOutput을 모두 실제 연산으로 정의한다.
  raw GLIM bit를 prediction proof의 leaf로 끝까지 보존할 수 있다.

틀림:
  이론식만으로 Transformer 승리, 자연 의미발견, 속도·전력 우위가 확인됐다는 주장.
  weighted logic/proof graph라는 재료 자체가 세계 최초라는 주장.

현재:
  과거 GLIM 실패대수와의 비동형 mechanism 가설 1개가 생겼다.
  코드·학습·GPU는 별도 승인 전까지 실행하지 않는다.
```
