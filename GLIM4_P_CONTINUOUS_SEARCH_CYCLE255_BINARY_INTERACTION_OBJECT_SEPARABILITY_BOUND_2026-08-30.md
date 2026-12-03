# GLIM4-P 연속탐색 Cycle 255 — 이진 상호작용 순열파괴와 object-separable 관측 경계

작성일: 2026-08-30  
판정: `NEW_POSITIVE_PRINCIPLE__DISTINCT_BINARY_INTERACTION_PATTERNS_CAN_BREAK_SLOT_PERMUTATION__RAW_AUTOREGRESSIVE_TEXT_LACKS_OBJECT_SEPARABLE_FULL_STATE_OBSERVATION__NO_READY_CANDIDATE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU_ORACLE = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
활성 GOAL:
  raw GLIM 문자-비트가 vector embedding 전처리로 사라지지 않고 learner와 ledger의 실제 연산이 되며,
  동적 의미·문맥 관계를 학습·보존·선택 읽는 일반 predictor를 찾는다.

현재 병목:
  environment-invariant relation type을 알아도 같은 type의 여러 occurrence row를 고르는 route는
  within-type permutation symmetry 때문에 식별되지 않는다.

이번 직접 질문:
  각 row마다 다르게 작용하는 sparse binary interaction이 그 순열을 깨고 nonvector 주소를 만드는가.

GOAL 직접 진전:
  성공했다면 learner가 exact ledger의 row마다 O(log K) interaction signature를 만들고 query가
  content similarity scan 없이 signature로 direct Read한다.

우회 방지:
  영상 disentanglement 성능이나 causal factor 이름을 GLIM 의미성공으로 세지 않는다.
  object·intervention target·paired state가 공급됐는지 먼저 센다.
```

## 새로 확인한 진짜 양성 원리

Cycle254의 순열경계는 단순 환경변화가 아니라 경쟁 occurrence마다 **서로 다른 차등 반응**이 필요하다고 했다.
BISCUIT은 이 조건이 실제 식별성 원리임을 보여준다.

잠재 causal variable을 `C_1,...,C_K`, 관측 regime을 `R_t`, 각 variable의 binary interaction을

```text
I_i^t = f_i(R_t, C^(t-1)) in {0,1}
```

로 둔다. 전이분포가 interaction별로 달라지고 모든 `i != j`의 interaction pattern이 dataset 전체에서 서로
구별되면 causal variable과 binary interaction을 함께 식별할 수 있다. 핵심은 interaction target 이름을 직접
주는 것이 아니라, **동일한 관측 regime에 대한 변수별 반응 서명**이 permutation을 깨는 것이다.

interaction이 previous state와 무관한 이상적 경우에는 `r`개 binary regime pattern이 `K`개 variable을
구별하므로 필요한 regime 수가 대략 `O(log K)`일 수 있다. 이는 `row마다 full semantic vector를 붙이지 않고
짧은 이산 반응 code로 direct address를 만든다`는 사용자의 learner+ledger 방향과 잘 맞는다.

## 문헌별 성공계약

### A. BISCUIT

BISCUIT의 관측은 `X^(t-1), R_t, X^t`다. `R_t`는 agent action 같은 observable regime이고,
`X^t=g(C^t)`는 latent causal state의 injective observation으로 가정한다. temporal causal graph는 이전 시점에서
현재 시점으로만 가고, 각 variable은 다른 variable과 동일하지 않은 interaction pattern을 가져야 한다.

따라서 target을 모르는 binary interaction도 이전·현재 **전체 상태 관측**의 차이에서 추정할 수 있다.
이는 Cycle254의 다음 조건을 실제로 만족시키지만, robotics/image의 full-state contract 아래서다.

### B. object-centric sparse perturbation

Mansouri 등은 multi-object scene을 한 Euclidean vector로 놓으면 object permutation 때문에 generative map의
injectivity가 깨지고, 기존 disentanglement score가 객체 수 `K`에 대해 `1/K` 한계를 보일 수 있음을 확인했다.
해법은 object-wise slot architecture와 paired sparse perturbation이다.

그러나 positive theorem의 입력은 다음을 가진다.

```text
paired samples:         (x, x')
sparse offsets:         한 property coordinate만 바뀌는 perturbation
object separability:    각 object가 disjoint pixel subset을 차지
local injectivity:      그 pixel subset이 해당 latent object를 복원
```

즉 sparse change만으로 되는 것이 아니라, 변화가 어느 관측부분에 나타났는지 object-wise로 분리할 수 있어야 한다.

### C. unsupervised object-slot identifiability

Brady 등은 외부 intervention 없이도 generative process가 compositional·irreducible이고 inference가 invertible하며
decoder inverse가 compositional이면 ground-truth object slot을 permutation과 slot-wise invertible function까지
식별할 수 있음을 보였다. 핵심은 각 관측부분이 최대 한 slot에만 기능적으로 의존하는 disjoint mechanism이다.

이 결과도 `관측을 생성한 독립부분`이 먼저 존재한다는 계약이지, 하나의 output이 여러 잠재 관계에 동시에
의존하는 임의 sequence에서 slot boundary를 공짜로 만드는 결과가 아니다.

## 종이 후보 — GLIM Binary Interaction Signature Ledger

```text
이름: GBISL (GLIM Binary Interaction Signature Ledger)

State:
  unordered live cells {(sigma_i, value_i, age_i)}와 GLIM-C.
  sigma_i는 관측 regime들에 대한 row i의 binary response code다.

Write(address,value):
  새 raw GLIM span을 value_i로 임시보존한다.
  regime r가 올 때 각 live row의 response bit I_i(r)를 sigma_i에 붙인다.
  충분히 다른 signature가 생기면 sigma_i를 direct radix address로 확정한다.

Compose(S_A,S_B):
  같은 row의 signature를 segment 경계에서 정렬할 수 있을 때 bitstring concatenate와 cell union.
  row correspondence가 없으면 Compose 자체가 다시 matching 문제다.

Read(query,state):
  current raw GLIM query가 요구하는 interaction signature를 계산하고 같은 sigma_i cell을 direct read한다.
  full content similarity scan은 하지 않는다.

Credit:
  next legal-choice NLL이 실제로 출력에 참여한 row와 interaction bit를 수정한다.
  nonparticipating row response까지 관측되지 않으면 credit assignment는 불완전하다.

LegalOutput:
  읽은 raw GLIM path와 local state를 GLIM-C legal branch energy에 넣고 합법문자 전체를 한 번 정규화한다.
```

성공한다면 PCBR처럼 supplied postfix 하나가 address를 바로 내는 것이 아니라, 여러 regime에 대한 response
fingerprint가 address를 **학습해 생성**한다. 이는 상태식 수준에서 새 시도다.

## raw autoregressive text에 대입한 결정적 반례

일반 text에서 시점 `t`의 관측은 모든 live relation row를 렌더링한 full state가 아니다.

```text
robotics/image: X_t = injective/object-separable g(C_1^t,...,C_K^t)
raw LM:         Y_t = one legal character sampled from p(. | C_1^t,...,C_K^t,local_t)
```

다음 글자 `Y_t` 하나는 많은 live row assignment가 같은 값을 낼 수 있는 many-to-one 방출이다. 한 글자는
subject, object, topic, tense, discourse와 local form의 영향을 동시에 받을 수도 있으므로 object-separable하지
않다. 언급되지 않은 relation row는 관측부분을 전혀 생성하지 않는다.

따라서 `R_t`가 보이더라도 `I_i^t`가 어느 row에서 1이었는지 raw stream에는 없다. 두 nonemitting row의
`sigma_i,sigma_j`와 payload를 함께 바꾸면 다음 글자분포가 같을 수 있다. 이 경우

```text
P(Y_t | R_t, sigma_i, sigma_j) = P(Y_t | R_t, sigma_j, sigma_i)
```

라서 interaction signature를 쓰는 행이 처음부터 알려지지 않는다. latent EM이나 Boolean search를 붙이면
factorial HMM/predictive quotient/program search이고, full mention alignment를 주면 parser·coreference·exact
ledger다. window를 크게 잡아도 모든 active relation을 injectively 렌더링하지 않으며, whole history를 넣으면
관측 누락 대신 장부 자체를 입력으로 되돌린다.

즉 BISCUIT의 `distinct interaction pattern`은 Cycle254의 필요조건을 충족하지만, text에서는 그 pattern을
row별로 관측하는 별도 **object-separable emission law**가 또 필요하다.

## 과거 실패사와 비동형/환원 감사

| 가까운 계열 | 같은 부분 | 이번에 새로 확인한 부분 | 현재 막힘 |
|---|---|---|---|
| Cycle42 environment invariance | 여러 regime | 평균 불변 type이 아니라 row별 binary response fingerprint | row response 미관측 |
| Cycle224 redundant witness | 양쪽 finite code | 여러 regime 조합으로 O(log K) instance code 가능 | natural two-sided response 없음 |
| Cycle236 three-view | latent component 식별 | interaction이 permutation을 깰 수 있다는 실제 theorem | aligned full-state view 없음 |
| Cycle242 supplied permutation action | action에 따른 state tracking | action target을 latent로 둘 수 있음 | injective state observation 필요 |
| PCBR | discrete address와 direct cell Read | fixed postfix 대신 learned response signature | signature Write가 circular |
| graph/cooccurrence ledger | relation event 누적 | distinct response code로 searchless radix address 가능 | event-to-row alignment가 supplied edge |

따라서 GBISL은 이름만 바꾼 기존 노브는 아니지만, raw text 계약에서는 `Write`와 `Compose`가 닫히지 않아
`READY_FOR_APPROVAL`이 아니다. response matrix를 임의 latent table로 두고 학습하는 코드도 열지 않는다.

## 근본·형식·공학 카드

```text
근본 구조:
  raw C/J/T proper-part와 legal choice event를 observable regime bit로 사용할 수 있다.
  그러나 canonical bit가 어느 live semantic row가 반응했는지를 직접 표시하지는 않는다.

형식 계약:
  row response가 관측되면 distinct signatures는 permutation을 global relabeling까지 줄일 수 있다.
  raw LM 방출은 full-state injective/object-separable observation이 아니므로 그 식별정리를 적용할 수 없다.

공학 경로:
  K개 row가 O(log K) signature로 유일해지면 radix direct Read와 bitset update가 가능하다.
  반대로 latent response를 모든 row에 대해 추론하면 O(K) scan·factorial inference·growing ledger 비용이 돌아온다.

generic 부분:
  causal representation learning, object slots, controlled/factorial HMM, binary code addressing.

GLIM 고유분:
  canonical proper-part regime가 OOV에서도 같은 row interaction law를 재생성하고 TOKEN/SHUFFLE보다
  짧은 signature+residual code를 만드는 부분. 현재 관측 양성 없음.

미확인:
  ordinary Korean text 안에서 모든 competing row 중 어느 하나가 반응했는지를 target 전에 보여주는
  object-separable GLIM event가 natural mass >=5%로 존재하는지.
```

## matched TRUE/SHUFFLE/TOKEN 관문

향후 자연 관측법칙이 발견돼도 세 arm에 동일한 live-cell 수, regime 수, response bit budget, radix depth,
update/read 횟수를 준다. 문서 ID·position·diff span은 세 arm 공통 side information으로 비용을 센다.

```text
필수 양성:
  TRUE - best(SHUFFLE,TOKEN) >= 0.03 BPC
  selective nonlocal mass >= 5%
  paired row-response identification accuracy가 matched controls보다 유의하게 큼
  law + signature + route/index + residual + search 총부호가 더 작음
```

현재는 row-response observable이 없어 이 관문 전 단계에서 중단한다.

## 판정

```text
맞음:
  서로 다른 binary interaction pattern은 같은 type slot의 permutation을 깰 수 있는 진짜 양성 원리다.
  짧은 response signature와 exact residual ledger의 결합은 이론상 searchless direct Read를 만들 수 있다.

틀림:
  희소 변화나 다음 글자 loss만 있으면 어느 relation row가 반응했는지도 자동 관측된다.
  object-centric 영상의 full-state/paired-perturbation 성과가 raw text relation routing을 증명한다.
  Slot Attention/VAE를 Boolean table로 바꾸면 정보계약까지 해결된다.

미확인:
  raw 또는 자연적으로 versioned text에 row별 sparse response를 제공하면서도 supplied semantic label이 아닌
  고질량 관측구조가 있는지.
```

따라서 이번 cycle은 `NO_NEW_HYPOTHESIS`보다 한 단계 진전된 **검증된 순열파괴 원리 + 정확한 관측 공백**이다.
GBISL의 코드·CPU·GPU는 열지 않는다.

## 다음 비동형 증거원

ordinary single stream 대신 자연 문서의 before/after revision이 paired sparse perturbation을 제공할 가능성을
감사한다. WikiAtomicEdits에는 8개 언어 4,300만 atomic edit가 있지만 대부분 한 contiguous span의 삽입/삭제라
semantic row의 동시 response까지 주는지는 미확인이고 한국어도 포함되지 않는다.

다음 cycle은 다음만 묻는다.

```text
자연 version pair의 sparse edit가 source row와 later dependent span의 공동변화를 관측시켜
GBISL의 I_i(r)를 실제로 쓰게 하는가,
아니면 diff target·parallel correction·exact alignment oracle 또는 edit-language-model로 환원되는가.
```

## 1차 출처

- Lippe et al., *BISCUIT: Causal Representation Learning from Binary Interactions*, UAI 2023:
  https://proceedings.mlr.press/v216/lippe23a.html
- Mansouri et al., *Object centric architectures enable efficient causal representation learning*, ICLR 2024:
  https://proceedings.iclr.cc/paper_files/paper/2024/hash/0396ca5a4c628936609aa819bfbca916-Abstract-Conference.html
- Brady et al., *Provably Learning Object-Centric Representations*, ICML 2023:
  https://proceedings.mlr.press/v202/brady23a.html
- Faruqui et al., *WikiAtomicEdits*, EMNLP 2018:
  https://aclanthology.org/D18-1028/

## 내부 근거

- `GLIM4_02_POST_GRBE_BINDING_GATE_CORRECTION_AND_PCBR_ALGEBRA_2026-08-27.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE42_INVARIANT_CAUSAL_RULE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE94_TIER_IDENTITY_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE209_ASSOCIATIVE_KNOWLEDGE_GRAPH_CUE_REDUCTION_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE224_NATURAL_REDUNDANT_RELATION_WITNESS_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE236_THREE_VIEW_AIA_REPEAT_BLOCK_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE242_RECENT_DISCRETE_SYMBOLIC_LM_REDUCTION_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE254_ENVIRONMENT_INVARIANCE_INSTANCE_PERMUTATION_BOUND_2026-08-30.md`

