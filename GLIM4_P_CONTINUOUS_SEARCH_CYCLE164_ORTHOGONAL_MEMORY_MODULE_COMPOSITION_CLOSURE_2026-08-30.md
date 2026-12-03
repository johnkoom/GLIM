# GLIM4-P 연속탐색 Cycle 164 — 직교 기억모듈 조립의 carrier-provenance 폐쇄

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__PRESERVE_OPERATE_COMPRESS_AND_CREDIT_MODULES_DO_NOT_COMPOSE_INTO_RAW_CARRIER_BIRTH`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU_EXPERIMENT = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE
```

## 활성 GOAL 카드

- 미해결 병목: raw GLIM proper-part로부터 자연 비국소 relation의 carrier·content·inverse query를
  next loss만으로 공동식별하는 법이 없다.
- 이번 질문: 최근 문헌에서 각각 성공한 보존·연산·압축·credit 모듈을 조립하면 Cycle163의
  carrier-birth 공백이 없어지는가?
- 성공 원인 우선: 각 논문이 실제로 개선한 한 축과 외부에서 공급받은 축을 분리한다.
- 범위 잠금: 좋은 generic 부품 네 개를 이어 붙인 것을 새 GLIM 상태대수라고 부르지 않는다.

## 네 성공의 정확한 범위

### A. 보존 — Flashback

COLING 2025 Flashback은 hidden-state 원소를 새 입력 변환값 또는 직전 값 중 하나로 선택하고,
overwrite 전에는 identity mapping을 유지한다. 이로써 먼 시점까지 값과 gradient가 변형 없이 전달되는
성공 원리를 명시했다. 실제 구현은 `h_t in R^D`, linear transform, elementwise max-pooling,
LayerNorm/GeLU/FFN이며 Transformer와 Mamba에 삽입됐다. 10B BPE token의 The Pile로 평가했다.

따라서 해결한 것은 **이미 정해진 hidden coordinate의 value preservation**이다. 어떤 occurrence를 어떤
relation address로 쓸지, query가 어느 coordinate를 읽을지는 만들지 않는다.

출처: https://aclanthology.org/2025.coling-main.575/

### B. 연산 — Emergent Discrete Controller

ICLR 2026 discrete controller는 Transformer block에 `ASSIGN/ADD/COMPARE/BRANCH` primitive를 넣고,
Gumbel-Softmax로 연산을 선택하며 registers·flags·optional memory를 program state로 둔다. bounded-step
program simulation과 relaxed trace 오차경계를 제공하고 algorithmic task의 length generalization을
개선했다.

따라서 해결한 것은 **공급된 primitive와 register 위의 discrete execution**이다. register identity,
operation vocabulary, symbolic task interface가 선행하며 raw text에서 binder·relation schema를 낳지 않는다.

출처:
https://proceedings.iclr.cc/paper_files/paper/2026/hash/2c8d9636f74d0207ff4f65956010f450-Abstract-Conference.html

### C. 압축 — property-centric relation decoder

NeurIPS 2025 relation-decoder 연구는 pretrained Transformer 내부의 relation별 linear decoder들을
order-3 tensor network로 압축했다. decoder가 개별 relation보다 `country-of-X` 같은 반복되는 coarse
semantic property를 추출한다는 cross-evaluation 결과가 압축 성공을 설명했다. 그러나 입력은 subject,
relation embedding, object embedding이고, dense tensor contraction과 SGD를 사용한다. relation embedding의
semantic information을 randomize하면 held-out pair 성능이 크게 떨어졌다.

따라서 해결한 것은 **이미 존재하는 vector relation ontology의 shared-property factorization**이다.
raw GLIM proper-part에서 property를 발명하거나 discrete carrier로 읽는 법은 아니다.

출처:
https://proceedings.neurips.cc/paper_files/paper/2025/hash/3dada6990a8e8af682ed2c9803793e38-Abstract-Conference.html

### D. credit — latent mixture of transition distributions

ICLR 2026 MTD 연구는 next token이 과거 고정 lag 중 하나의 token과 known transition matrix에서
생긴다고 두고, lag mixture weight를 context 안에서 Mirror Descent로 추정하는 Transformer 구성을
제시했다. 즉 fixed candidate lag의 중요도를 next loss로 갱신하는 credit 원리는 명확하다.

따라서 해결한 것은 **미리 열거된 위치 selector의 continuous weight learning**이다. 후보 relation은
`lag=1..m`, state는 simplex weight vector, content law는 known transition matrix이므로 동적 address birth가
아니다.

출처:
https://proceedings.iclr.cc/paper_files/paper/2026/hash/3b1bfefbed0481b7ff45a3b7a9837903-Abstract-Conference.html

## carrier-provenance 폐쇄정리

모듈 `M`의 입력에서 query가 구별 가능한 carrier 집합을 `C_in(M)`, 출력 carrier 집합을
`C_out(M)`이라 하자. 다음 성질을 carrier-nongenerative interface라 정의한다.

```text
C_out(M) subseteq rename(C_in(M)) union C_fixed(M)
```

여기서 `C_fixed`는 모듈 설계가 미리 준 position, register, vector coordinate, lag, predicate schema다.
즉 모듈은 기존 carrier를 보존·재명명·혼합할 수 있지만 raw 관측에서 새 relation equivalence class를
출생시키지는 않는다.

모든 `M_i`가 이 성질을 가지면 합성 `M_k o ... o M_1`도 같은 성질을 가진다. 귀납적으로

```text
C_k subseteq rename(C_0) union C_fixed(M_1) union ... union C_fixed(M_k).
```

따라서 시작 carrier와 fixed carrier 어디에도 raw GLIM에서 태어난 relation address가 없으면,
조립 결과에도 없다. 이 정리는 모든 가능한 비선형 learner가 carrier를 발명할 수 없다는 주장이 아니다.
이번에 감사한 **명시 인터페이스 그대로**의 부품 조립이 누락된 연산을 자동 생성하지 않는다는 exact
provenance 정리다.

네 문헌의 fixed carrier는 각각 다음이다.

```text
Flashback           : hidden coordinate
Discrete Controller : register/flag/memory slot
Relation Tensor     : supplied subject/relation/object embedding coordinate
MTD Mirror Descent  : lag index
```

## 조립 후보의 실패사 환원

가장 강한 종이 조립을 다음처럼 두어도 공백은 남는다.

```text
GLIM bit input
 -> discrete controller가 write/overwrite 선택
 -> Flashback register가 value 보존
 -> property factor가 register sharing
 -> MTD credit가 read 후보 가중
 -> GLIM legal output
```

| 조립 부품 | 가장 가까운 권위 계열 | 같은 상태 불변량 | 비동형 차이 |
|---|---|---|---|
| controller registers | Cycle35/46/109 | bounded register 또는 growing tape | 없음 |
| Flashback overwrite | RWKV/mLSTM·fixed slot memory | vector coordinate gate | 값 보존만 더 강함 |
| property factor | Cycle57/128/148 | vector/tensor 또는 supplied block relation | 없음 |
| MTD lag credit | Cycle21/31/162 | fixed-lag mixture/context mixer | 없음 |

raw GLIM bit를 controller 입력에 넣는 것만으로는 충분하지 않다. controller가 canonical proper-part에서
새 relation carrier를 만드는 primitive가 명시되지 않았기 때문이다. 그 primitive를 program search로
찾으면 Cycle15/82–85로, occurrence key를 register에 쓰면 Cycle35/46/109로, property vector를 학습하면
Cycle57/128로 돌아간다.

## 여섯 메커니즘·근본·형식·공학 판정

```text
State:
  fixed registers + real hidden coordinates + lag-weight vector + supplied relation factors.
  새 raw-GLIM relation equivalence class는 없음.

Write:
  controller가 fixed slot을 고르고 Flashback이 overwrite한다.
  address primitive와 binder는 선행한다.

Compose:
  bounded controller trace는 합성할 수 있으나 Flashback/MTD 전체에
  S(A++B)=Compose(S(A),S(B))인 고정크기 exact law는 제시되지 않는다.

Read:
  fixed register/coordinate/lag를 선택한다. 새 content-dependent inverse query가 아님.

Credit:
  gradient·Gumbel selector·Mirror Descent가 도달 가능하다.
  그러나 supplied carrier 중 선택할 뿐 carrier 출생을 학습하지 않는다.

LegalOutput:
  원 논문들은 token softmax 또는 task output이다.
  GLIM grammar를 붙일 수 있지만 새 relation law는 아니다.

근본 구조:
  canonical GLIM proper-part가 네 성공 원인의 어느 carrier도 정의하지 않는다.

형식:
  carrier-provenance 폐쇄는 명시한 nongenerative interface 아래 exact다.
  일반 learner 불가능 정리로 확대하지 않는다.

공학:
  원 조립은 vector, dense tensor, irregular register control을 모두 가져 GPU 이점도 불명확하다.
  실행할 새 후보가 없으므로 CPU/GPU는 0이다.
```

## 판정과 다음 비동형 조건

```text
맞음:
  값 보존, discrete execution, relation-property 압축, selector credit는 각각 검증된 성공 원리다.
  네 부품의 명시 인터페이스를 이어도 공급되지 않은 raw carrier birth는 생기지 않는다.

틀림:
  generic 성공부품을 모두 조립하면 빠진 relation-address 발명이 자동 해결된다는 주장.
  raw GLIM bit를 입력단에 유지했다는 사실만으로 semantic carrier가 GLIM 소유가 된다는 주장.

미확인:
  next loss가 canonical proper-part에서 data-induced carrier equivalence를 직접 발명하는 연산의 존재.

판정:
  NO_NEW_HYPOTHESIS__PRESERVE_OPERATE_COMPRESS_AND_CREDIT_MODULES_DO_NOT_COMPOSE_INTO_RAW_CARRIER_BIRTH
```

다음 문헌·수학 감사의 비동형 조건은 `carrier-generative primitive U`다.

```text
C_out(U) not_subseteq rename(C_in(U)) union C_fixed(U)
```

그리고 새 carrier가 임의 ID가 아니라 다음을 동시에 만족해야 한다.

1. raw GLIM proper-part와 next-choice loss만으로 출생한다.
2. unseen occurrence에도 shared law로 재생성된다.
3. content와 분리돼 inverse query로 선택 읽힌다.
4. chunk Compose 뒤에도 carrier identity가 보존된다.
5. proper-part intervention으로 carrier와 output이 함께 바뀐다.
6. 자연 적용질량 `>=5%`, TRUE-best(SHUFFLE,TOKEN) `>=0.03 BPC`를 예측한다.

이 `U`가 식으로 나오기 전에는 네 generic 부품의 코드·CPU·GPU 조립을 금지한다.

