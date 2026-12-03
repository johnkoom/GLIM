# GLIM4-P 연속탐색 Cycle 143 — HBR-KT collapsed relation coder 감사

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-KT`  
판정: `CLOSED_BY_CYCLE148__DEPLOYED_READ_TOKEN_SIMULATION`

## 이전 턴 진전 판정

Cycle138~142는 단순 상태보고가 아니라 실제 증거를 바꿨다. `pclabel` type 오류를 공식 소스로 확정해
고쳤고, 2-thread와 1-thread 모두 native exit 139임을 확인해 current exact image의
`LayeredBlockState` 경로를 폐쇄했다. HBR 수식은 반증되지 않았지만 해당 binary를 더 바꾸는 것은 실패
반복이다.

## 사용자 지시 잠금

```text
목표:
  문자-비트와 legal execution/composition을 보존하면서 동적 의미·문맥 관계를 학습·선택 읽는
  GLIM 고유 일반 예측기관을 만든다.

반드시 지킬 것:
  raw canonical GLIM provenance, bounded online Compose, analytic Read, causal Write,
  TRUE/SHUFFLE/TOKEN, natural BPC와 total state/실측 효율 분리.

하면 안 되는 것:
  dense embedding/attention/외부 pretrained model, graph-tool LayeredBlockState 재시도,
  FCG/RCR/exact follower ledger 재탕, 응용과제 전환, toy를 자연성공으로 확대.

이번에 허가된 범위:
  이론·문헌·수학 감사와 새 CPU toy 사전등록까지. 새 후보 code/run은 별도 정확 승인 전 0회.
```

현재 GPU0 RTX 3060은 사용 중이고 GPU1 RTX 3060 Ti는 idle이지만 이 후보에는 GPU를 쓰지 않는다.
`glim_gpu.queue.guard=0`, queue `lock_memory.holder=null`이고 GLIM Python 학습 process는 확인되지 않았다.

## 활성 GOAL 카드

```text
활성 GOAL 원문:
  글림의 문자-비트 직접 치환과 합법 실행·조립 구조가 일반 벡터 임베딩의 전처리 장식으로
  소실되지 않으면서, 말뭉치의 동적 의미·문맥 관계를 학습·보존·선택 읽기하는 GLIM 고유
  일반 예측 알고리즘 후보를 도출한다.

현재 미해결 병목:
  raw FORM과 causal CONTEXT가 공유하는 이산 관계법칙을 외부 불안정 fitter 없이 학습하고,
  미관측 segment-word 관계를 정규화된 확률로 읽는 법.

직접 메커니즘:
  두 relation의 edge event를 KT universal mixture로 부호화하고 WORD partition을 공유한다.
  현재 prefix는 fitted SEGMENT block posterior를 만들고 next WORD를 선택 읽는다.

직접 측정:
  toy KT/partition/read/Compose/legal exactness, 이후 natural 1M TRUE gain/control margin/nonlocal mass,
  model bits, CPU wall/RSS와 생존 뒤 GPU read throughput.

성공 시 달라지는 것:
  graph-tool 없이 raw GLIM FORM이 미관측 CONTEXT 확률을 바꾸는 self-contained discrete predictor가 생긴다.

우회 방지:
  topic coherence나 cluster 그림이 아니라 canonical legal next-bit BPC만 최종 판정한다.
```

## 성공 원리에서 새 불변량까지

```text
검증된 성공 원리 A:
  GLIM4-01/LCC처럼 미래예측에 쓰일 raw evidence와 legal output을 버리지 않는다.

검증된 성공 원리 B:
  mLSTM 양성처럼 주소와 내용을 분리하고 현재 query로 필요한 관계를 선택한다.

아직 없던 능력:
  dense vector나 observed-edge 장부 없이 unseen relation을 만드는 안정된 공유법칙.

새 메커니즘:
  relation별 KT-integrated block law + 세 node type의 CRP partition prior + analytic posterior Read.

새 상태 불변량:
  raw edge multiplicity가 어떤 순서로 들어와도 동일한 정수 sufficient counts와 canonical partition
  code를 만들고, deployed online state는 마지막 63개 fit-known WORD-ID/OOV 사건만 보존한다.

고유 예측:
  같은 CONTEXT와 capacity에서 canonical TRUE FORM만 WORD partition을 유용하게 바꿔
  SHUFFLE/TOKEN보다 nonlocal legal-bit BPC를 낮춘다.

가장 싼 반증:
  KT 정규화, partition label 불변성, posterior word mass, sparse trie 합 또는 bounded Compose 중
  하나라도 exact toy에서 깨지면 자연자료 전에 닫는다.
```

## 문헌 환원

generic 원리는 새것이라고 주장하지 않는다.

1. Dhillon et al.의 information-theoretic co-clustering은 sparse co-occurrence table의 row/column을
   동시에 discrete cluster로 묶고 mutual information 보존을 단조 개선한다.
2. Bekkerman et al.의 multi-way distributional clustering은 여러 entity type의 pairwise interaction을
   하나의 공유 clustering objective로 결합한다.
3. KT estimator는 finite alphabet multinomial을 Dirichlet `1/2`로 적분한 parameter-free universal code다.
4. Peixoto의 microcanonical SBM은 partition inference, description length, unseen-edge law의 선례다.

HBR-KT의 연구질문은 이들을 새것이라 부르는 게 아니라, canonical GLIM FORM과 causal CONTEXT를 같은
WORD partition에 묶은 뒤 GLIM legal-bit prediction에서 matched ownership이 생기는지다.

근거:

- https://www.cs.utexas.edu/~inderjit/public_papers/kdd_cocluster.pdf
- https://icml.cc/Conferences/2005/proceedings/papers/006_MultiWay_BekkermanEtAl.pdf
- https://doi.org/10.1109/TIT.1981.1056331
- https://arxiv.org/abs/1610.02703

## HBR-KT build model

node type은 `WORD=W`, `SEGMENT=S`, `LITERAL=L`이고 relation은 다음 둘이다.

```text
CONTEXT C: S -- W weighted edge
FORM    F: W -- signed canonical GLIM literal weighted edge
```

partition은 `z_S,z_W,z_L`, block 수는 `B_S,B_W,B_L`이다. 서로 다른 type은 처음부터 다른 block
space라 cross-type collapse가 없다. 관계마다 edge multiplicity sequence를 독립적으로 부호화하지만
`z_W`는 공유한다.

길이 `K` count vector `c`, `N=sum c`의 KT log mixture를 정의한다.

```text
KT_K(c) = lgamma(K/2) - lgamma(N+K/2)
          + sum_i [lgamma(c_i+1/2) - lgamma(1/2)]
```

relation `R=(A,B)`에서 block-pair count를 `e_ab`, node degree를 `k_i`라 하면

```text
M_R(z_A,z_B)
  = KT_(B_A*B_B)({e_ab})
    + sum_a KT_(n_a)({k_i : z_i=a})
    + sum_b KT_(n_b)({k_j : z_j=b})
```

이다. 이는 edge마다 먼저 block pair를 고르고, 각 block 안에서 실제 endpoint를 고르는 normalized
degree-corrected categorical model의 parameter를 전부 적분한 log evidence다.

정확한 data object는 원래 corpus order의 **ordered edge-event sequence**다. 이 식을 unordered weighted
count-table의 probability라고 부르지 않는다. hierarchical sequential predictive와 gamma form의 동치는
Cycle144 toy에서 별도 검사한다.

각 type partition에는 concentration을 튜닝하지 않는 `alpha=1` CRP prior를 쓴다.

```text
CRP(z_T) = sum_g lgamma(n_g) - lgamma(N_T+1)

J(z_S,z_W,z_L) = M_C(z_S,z_W) + M_F(z_W,z_L)
                  + CRP(z_S) + CRP(z_W) + CRP(z_L)
```

`Theta`는 `J`가 큰 canonical unlabeled partition과 relation sufficient counts다. 모든 항은 정수 count와
`lgamma`로 닫히며 dense embedding, native extension, graph-tool entropy API가 없다. flat bottom
partition의 가능한 집합은 유지하고 proper fixed `CRP(alpha=1)` prior가 block 수를 선택한다.
이는 universal partition code라는 주장이 아니며, graph-tool hierarchy prior를 self-contained law로
교체한 것이다. 정확한 주장 경계는 Cycle146이 우선한다.

## exact posterior Read

아래 Read는 Cycle145 교정이 권위다. 현재 prefix의 fit-known WORD별 count `a_w`를 추가한다.

fitted CONTEXT count만 쓴다. 현재 64-word segment prefix에서 known WORD block count를 `c_b`,
`m=sum_b c_b`라 한다. `m=0`이면 local base로 fallback한다.

SEGMENT block `a`의 log posterior score는

```text
R_a(h) = log(n_a/N_S)
       + lgamma(e_a+B_W/2) - lgamma(e_a+m+B_W/2)
       + sum_b [lgamma(e_ab+c_b+1/2) - lgamma(e_ab+1/2)]

omega_a(h) = softmax_a R_a(h)
```

이다. 다음 WORD block과 word의 posterior predictive는

```text
p(b|a,h) = (e_ab+c_b+1/2) / (e_a+m+B_W/2)
p(w|b,h) = (k_w+a_w+1/2) / (e_b+c_b+n_b/2)

q(w|h) = sum_a omega_a(h) p(z_W(w)|a,h) p(w|z_W(w),h)
```

이다. 각 단계가 정규화되므로 `sum_known_w q(w|h)=1`이다. unseen segment-word edge에도 모든 항이
양수라 FCG/RCR의 observed-address lookup과 다르다.

known-word executable trie node `v`에

```text
T[v,b] = sum_(w below v,z_W(w)=b) (k_w+1/2)
A[v,b,h] = sum_(w below v,z_W(w)=b) a_w
F_b(h) = [sum_a omega_a(h) p(b|a,h)] / (e_b+c_b+n_b/2)
M(v|h) = sum_b F_b(h) [T[v,b]+A[v,b,h]]
```

를 쓰면 branch mass는 모든 word를 호출하지 않고도 exact다. dense `B_S x B_W` read는
`(c_b+1/2)` baseline과 sparse `e_ab` product로 분해해 같은 장치에서 따로 실측한다.

## deployed State와 Compose

training ledger `W_build`는 weighted edge union이며 fit 뒤 폐기한다. 배포 state는 `Theta`, trie cache,
local base와 아래 online state다.

```text
r(X)    = number of closed word events mod 64
tail(X) = last min(number of events,63) elements of {fit-known WORD ID, OOV}
active(X) = empty if r=0, otherwise last r elements of tail

S_Theta(X) = (r,tail,current GLIM grammar/trie state)
```

```text
Compose(A,B):  # whitespace-aligned closed WORD-event chunks only
  r = (r_A+r_B) mod 64
  tail = suffix_63(tail_A ++ tail_B)
```

Read가 `active`의 WORD-block histogram에만 의존하므로
whitespace-aligned P-state에서 `S(A++B)=Compose(S(A),S(B))`와 결합법칙이 exact다. bit/token 중간
chunk는 HBR-P Compose 입력이 아니며 GLIM-C grammar state가 순차 실행한다. corpus와 함께 자라는 suffix
row나 segment address를 online state에 두지 않는다.

## matched FORM control 교정

Cycle147이 권위다. 세 arm은 같은 CONTEXT뿐 아니라 FORM의 모든 WORD row degree, signed-literal column
degree와 total multiplicity를 exact 공유한다. SHUFFLE은 같은 row-degree 안의 whole-row permutation이고,
TOKEN은 exact literal-stub permutation으로 만든 unique whole-word null이다. 기존 character-code
permutation/random code처럼 literal margin이 달라지는 control은 HBR-KT ownership 판정에 쓰지 않는다.

## 여섯 메커니즘

| 항목 | HBR-KT 계약 |
|---|---|
| State | raw build graph; fitted discrete partitions/counts; executable trie; 최대 63 WORD-ID/OOV 사건 |
| Write | target 예측 뒤 whitespace에서만 known word block/OOV 사건 append; build 때 raw FORM/CONTEXT count |
| Compose | weighted build graph union+global refit; deployed state는 mod-64/suffix-63 monoid |
| Read | KT segment-block posterior와 analytic unseen-edge word mixture, sparse trie exact 합 |
| Credit | FORM/CONTEXT edge의 KT+CRP codelength credit; calibration next-bit NLL의 lambda credit |
| LegalOutput | canonical GLIM prefix-free branch에서 `q`와 local base를 convex mixture, mass 1 |

## 근본·형식·공학 카드

```text
근본 구조:
  WORD leaf가 raw canonical signed literals에 직접 연결되고 같은 executable bits로 legal output한다.

형식 계약:
  KT와 posterior Read는 normalized, Compose는 bounded exact monoid, target-before-Write를 강제한다.

공학 경로:
  CPU reference로 objective를 검증한다. natural fitter는 sparse integer deltas, Read는 sparse reductions다.
  생존 뒤에만 Read/scoring을 GPU1로 이식하며 offline fitter는 병목이 아니면 CPU에 남길 수 있다.

generic 부분:
  KT universal mixture, CRP partition prior, multi-way co-clustering, class-based word prediction.

GLIM 고유분:
  CONTEXT를 고정한 canonical FORM의 TRUE 대 SHUFFLE/TOKEN nonlocal legal-bit BPC 차이뿐이다.

미확인:
  natural BPC, compression, scalable fitter, Transformer 품질·기울기, CPU/GPU 속도·메모리·전력 우위.
  online Read는 compiled z_W를 쓰므로 raw FORM의 매-step 재실행과 OOV form-conditioned Read도 미확인.
```

## 전체 실패사 환원

```text
새 핵심 연산:
  두 typed relation의 shared WORD partition을 KT-integrated evidence로 학습하고 posterior unseen edge를 읽음.

가장 가까운 과거 계열:
  FCG/Cycle67, RCR/Cycle80, exact ledger, HBR-CL/Cycle128~142.

같은 점:
  sparse raw relation graph와 integer block/count state를 쓴다.

과거 실패 원인:
  FCG는 observed successor vote, RCR은 given-neighborhood hash라 unseen completion law가 없었다.
  HBR-CL은 algorithm 반증 전 external LayeredBlockState binary가 반복 segfault했다.

비동형 차이:
  HBR-KT는 자체 normalized universal code와 analytic posterior predictive를 가지며 native fitter API가 없다.
  모든 unseen block/word 항이 add-half law로 양수이고 online state는 observed edge address를 저장하지 않는다.

코드 전 반례:
  KT sequence/gamma 불일치, relabel에 따른 J 변화, q mass 불일치, sparse trie 오차,
  Compose 불일치가 하나라도 나오면 즉시 닫는다.
```

## 판정

HBR-KT는 전세계적으로 새 co-clustering 원리라는 후보가 아니다. 그러나 GLIM 목표 안에서는 실패한
graph traversal/hash와 state algebra가 다르고, HBR-CL의 좋은 인과사슬을 외부 binary 없이 완결한다.
따라서 자연자료가 아니라 순수 Python 대수 toy 하나만 사전등록할 가치가 있다.
