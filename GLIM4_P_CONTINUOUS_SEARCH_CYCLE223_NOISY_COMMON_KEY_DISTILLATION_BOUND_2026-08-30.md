# GLIM4-P 연속탐색 Cycle 223 — noisy common-key 비상호 증류 경계

날짜: 2026-08-30  
판정: `NO_APPROXIMATE_ESCAPE_WITHOUT_REDUNDANT_STRUCTURE__NOISY_COMMON_KEY_NEEDS_A_NEW_SHARED_LAW`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문

Cycle222의 exact support component가 희귀 noise edge 하나에 붕괴한다. source와 query가 작은 오류를
허용한 Boolean key를 각각 계산하면 더 강한 common route를 얻을 수 있는지 본다.

```text
K_w = f(X^n)
K_q = g(Q^n)
maximize P(K_w = K_q), H(K_w)
```

## non-interactive correlation distillation의 경계

Gács-Körner common information이 0인 correlated source에서도 approximate agreement 확률은 1/2보다
높을 수 있다. 그러나 doubly symmetric binary source에서 balanced 한 bit를 뽑는 두-view 문제는 여러
noisy sample을 복잡하게 섞는다고 자동으로 agreement가 증폭되지 않는다. 고전 NICD 결과에서 한 좌표를
그대로 읽는 dictator가 최적이다.

즉 product noise 아래

```text
many weakly correlated bit pairs
  -> Boolean compression
  != more reliable balanced common bit for free
```

다수결·parity·새 Boolean 회로가 새 공통정보를 만들지 않는다. 개선하려면 latent block, repeated codeword,
non-product redundancy, communication 중 하나가 추가돼야 한다.

## GLIM에 적용

GLIM source/query views가 같은 hidden relation의 noisy 복사라면 approximate key를 생각할 수 있다. 하지만
그 hidden relation과 redundancy 구조가 raw corpus에서 먼저 식별돼야 한다.

```text
fixed independent bit noise        -> NICD bound; 단순 key 증류 이득 없음
repeated latent relation witnesses -> topic/block/error-correcting law가 선행
communication through memory       -> query protocol/index와 stored auxiliary bits 필요
learned f,g                         -> paired supervision + Boolean program/embedding learner
```

GLIM의 legal bits는 한 글자 내부 redundancy/제약을 주지만, 서로 다른 source/query 표현이 같은 semantic
codeword의 noisy 복사라는 근거는 아니다.

## 가장 강한 종이 후보와 과거 환원

두 bit-circuit `f_w,f_q`를 raw GLIM frames에서 학습해 agreement와 entropy를 함께 최대화하고 value ledger를
key로 나누는 방법을 적을 수 있다.

```text
State:       paired samples, two Boolean circuits, key->value ledger
Write:       f_w(source) key에 value 기록
Compose:     circuit 고정 뒤 ledger union
Read:        f_q(query) key bucket만 조회
Credit:      key agreement + entropy + next-bit NLL + MDL
LegalOutput: GLIM-C normalize
```

그러나 이는 GLIM3-108A의 center/context binary composer와 같은 두-view key 학습 대수다. 108A는 ordered
adjacent context 신호는 control보다 `+5.603%p` 배웠지만 term-disjoint definition advantage `-0.007457`,
relation dev BA `0.46875`로 relation 전이에 실패했다. CCA/contrastive·PPMI signature로 넓히면 108B 및
vector multiview learner로 돌아간다.

## 새로 남는 필요조건

approximate common route가 다시 열리려면 raw natural GLIM에 다음이 필요하다.

```text
relation별 repeated witness code C_z
source와 query가 C_z의 서로 다른 subset을 관측
noise가 독립 product가 아니라 GLIM legal composition law로 교정 가능
decoder가 matched TOKEN/SHUFFLE보다 짧고 heldout에서도 합의
```

이를 `redundant relation witness code` 조건으로 고정한다. 단순 correlation이나 많은 bit 수는 충분하지 않다.

## 근본·형식·공학 판정

```text
근본:
  f,g가 raw GLIM bits를 직접 읽을 수는 있으나 semantic redundancy가 GLIM에서 나온다는 증거는 없음.

형식:
  approximate disagreement은 misroute 확률과 next-bit NLL로 반드시 지불해야 한다.
  exact Compose는 circuits 동결 뒤 ledger union에서만 성립.

공학:
  Boolean circuits와 key buckets는 packed 실행 가능하지만 paired edge와 exception ledger가 자란다.

generic 부분:
  NICD, noise-stable Boolean functions, two-view representation learning.

GLIM 고유분:
  legal composition이 relation witness의 error-correcting decoder가 되는 부분이며 현재 미확인.
```

## 판정

```text
맞음:
  exact key를 완화하면 nonzero agreement route는 만들 수 있다.

틀림:
  여러 noisy GLIM bit를 Boolean 회로로 섞기만 하면 안정된 semantic common key가 생긴다.
  108A류 두-view bit composer의 objective만 바꾸면 새 가설이 된다.

미확인:
  natural language에 canonical GLIM-owned redundant relation witness code가 존재하는지.
```

Boolean key composer 코드는 열지 않는다. 다음은 `redundant relation witness code`를 실제로 제공하는
자연 현상 또는 형식 언어가 5% 질량과 general content를 동시에 갖는지 감사한다.

## 1차 출처

- Mossel et al., *Non-interactive Correlation Distillation, Inhomogeneous Markov Chains, and the Reverse Bonami-Beckner Inequality*:
  https://arxiv.org/abs/math/0410560
- Li & Médard, *Boolean Functions: Noise Stability, Non-Interactive Correlation Distillation, and Mutual Information*:
  https://arxiv.org/abs/1801.04462
- Yu & Tan, *Common Information, Noise Stability, and Their Extensions*:
  https://arxiv.org/abs/2211.01788

## 내부 근거

- `GLIM3_108A_결과판정.md` (git `0446671^`)
- `glim3_108a_frame_composed_binary_skipgram_results.json`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE103_SELF_SUPERVISION_IDENTIFIABILITY_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE222_GACS_KORNER_COMMON_ROUTE_AUDIT_2026-08-30.md`
