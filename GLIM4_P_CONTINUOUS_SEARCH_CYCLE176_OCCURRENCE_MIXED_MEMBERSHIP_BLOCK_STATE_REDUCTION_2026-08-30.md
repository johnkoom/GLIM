# GLIM4-P 연속탐색 Cycle 176 — occurrence mixed-membership block state 환원

작성일: 2026-08-30  
상태: `NO_NEW_HYPOTHESIS`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
활성 GOAL:
  raw GLIM bit가 동적 relation의 Write/Compose/Read/Credit에 직접 남는 일반 predictor.

현재 병목:
  후보열거 전에 past Write와 current query가 같은 address를 만드는 자연법칙이 없다.

이번 후보:
  HBR의 fixed word-type block을 버리고, 단어 occurrence마다 현재 관계문맥에서
  sender/receiver block을 새로 추론하는 mixed-membership discrete state.

직접 측정값:
  raw edge birth, inverse query, Compose, per-occurrence storage, GLIM literal causal path,
  matched TRUE/SHUFFLE/TOKEN nonlocal BPC.

범위 보존:
  graph clustering 응용이 아니라 general next-choice relation state로만 감사한다.
```

## 외부 성공원리

Mixed-membership stochastic blockmodel(MMSB)은 한 node를 하나의 고정 cluster로 묶지 않고,
상대 node와 interaction마다 서로 다른 sender/receiver latent role을 뽑는다. 따라서 context에 따라
같은 단어가 다른 역할을 갖게 하는 원리는 fixed HBR partition보다 강하다. Dynamic MMSB는 역할의
시간 변화와 persistence도 모델링한다.

그러나 원 모델의 관측은 이미 endpoint가 정해진 pairwise relation matrix `R(p,q)`다. 각 node는
`K`차원 membership row `pi_p`를 갖고, 각 observed edge마다 role indicator를 추론한다. 즉
**관계 edge와 node identity가 입력으로 공급된 뒤** 그 edge의 block 구조를 압축하는 모델이다.

## 최선형 GLIM 이식의 6개 기구

후보를 `GLIM4-P/OCMB`(occurrence-conditioned mixed block)로 적으면 다음과 같다.

```text
State:
  block-pair count B, node membership pi, active occurrence role z,
  block별 raw GLIM legal-form emission counts.

Write(address,value):
  current occurrence와 context endpoint 사이 observed edge가 들어오면
  sender/receiver z를 posterior/MAP으로 정하고 B와 form emission을 갱신.

Compose:
  z가 고정된 graph 조각은 count addition.
  latent sequential 조각은 boundary role transfer matrix의 multiplication.

Read(query,state):
  current node와 observed neighbor를 바탕으로 role을 추론한 뒤
  block-pair missing-edge 확률과 next legal-form 확률을 읽음.

Credit:
  observed edge와 next legal choice의 collapsed/variational log likelihood.

LegalOutput:
  block별 GLIM-C legal trie mass를 합쳐 joint probability 1을 유지.
```

형식은 적을 수 있지만 세 군데가 GOAL을 통과하지 못한다.

## 환원 1 — edge가 먼저 필요하다

MMSB가 답하는 것은

```text
given nodes p,q and observed relation sites -> latent interaction roles
```

이지

```text
raw character stream -> which occurrences are related and which future query asks for them
```

가 아니다. language에서 edge를 fixed window로 만들면 co-occurrence/PPMI/context graph이고,
parser·coreference·entity annotation으로 만들면 supplied schema다. 모든 occurrence pair를 만들면
quadratic relation ledger다. 따라서 mixed membership은 address/query birth 뒤의 compressor다.

## 환원 2 — context-dependent role도 저장비를 없애지 않는다

원 MMSB의 node별 `pi_p`는 node 수에 따라 자라는 `N x K` real-valued membership table다.
interaction별 role을 미래 selective Read에 보존하면 edge/occurrence 수에 따라 `z` ledger가 자란다.

이를 없애고 최근 role posterior만 bounded state로 두면 next prediction은 HMM/WFA/predictive latent로
환원된다. 특정 과거 occurrence를 inverse Read할 수 없다. posterior를 exact 유지하면 K-vector이고,
MAP 한 칸으로 줄이면 uncertainty와 다중 role evidence를 버린다.

## 환원 3 — raw GLIM form emission은 query address가 아니다

매 occurrence에서 `P(phi(word)|z)`를 직접 계산하면 raw GLIM literal이 causal path에 남는 것은 맞다.
하지만 known word에서 TOKEN은 fixed compiler 뒤 같은 likelihood를 계산할 수 있다. form만으로 `z`를
정하면 Cycle148의 static FORM class, context edge까지 쓰면 relation graph/latent model이 의미를 소유한다.

즉 dynamic occurrence block은 HBR의 polysemy 한계를 고치지만, GLIM proper-part가 relation endpoint와
current inverse query를 함께 만드는 새 법칙은 아니다.

## Compose 감사

frozen parameters와 fixed local factors에서 segment likelihood는 KxK transfer matrix로 나타낼 수 있고
matrix multiplication으로 associative Compose가 가능하다. 그러나 이는 WFA/HMM의 상태대수다.

online variational/MCMC로 `pi,z,B`를 다시 추론하면

```text
Fit(A ++ B) != Compose(Fit(A), Fit(B))
```

가 일반적이며 global refit이다. occurrence assignments나 sufficient graph를 함께 들고 가면 exact해지지만
다시 growing ledger다.

## 근본 구조·형식·공학 카드

```text
근본 구조:
  raw GLIM legal form을 block emission에 직접 넣을 수 있으나 edge/address는 GLIM이 만들지 않는다.

형식 계약:
  fixed-latent Compose는 WFA matrix product, exact occurrence Read는 growing assignments가 필요하다.

공학 경로:
  block-pair law는 full edge matrix보다 작을 수 있으나 node memberships, occurrence roles,
  inference iterations와 raw edge ledger를 total cost에 포함해야 한다.

generic 부분:
  mixed-membership posterior, block-pair likelihood, dynamic state-space role.

GLIM 고유분:
  block별 legal-form emission과 local form sharing뿐이다.

미확인 주장:
  canonical form emission이 context-derived occurrence role의 nonlocal prediction을 controls보다 줄인다.
```

## 판정

```text
맞음:
  occurrence마다 다른 discrete role은 fixed word class보다 polysemy와 asymmetric relation을 잘 표현한다.
  block law는 관측 graph의 missing edge를 단순 table보다 일반화할 수 있다.

틀림:
  MMSB가 raw language에서 relation edge·endpoint·query를 발명한다.
  occurrence role로 바꾸면 HBR의 token lookup 문제가 곧 GLIM-owned inverse Read로 해결된다.
  mixed membership이 비벡터·비장부 fixed state다.

미확인:
  raw GLIM event 자체에서 고질량 nonlocal edge와 query를 동시에 만드는 observable relation site.
```

최종 판정은

`NO_NEW_HYPOTHESIS__OCCURRENCE_MIXED_MEMBERSHIP_SOLVES_FIXED_CLASS_POLYSEMY_BUT_PRESUPPOSES_RELATION_EDGES_AND_REDUCES_TO_WFA_OR_GROWING_ROLE_LEDGER`

이다. HBR의 block/role 수나 fitter를 바꾼 수리실험은 열지 않는다.

## 다음 비동형 조건

다음 입력은 latent block algorithm이 아니라 raw GLIM stream에서 target을 보기 전에 관측되는
`relation site` 자체여야 한다.

```text
Site_t = Site(raw GLIM prefix at t)
Site_t determines:
  which past occurrence receives Write,
  which later context emits its inverse Query,
  without pair enumeration or external graph/schema.
```

그 site가 natural nonlocal mass `>=5%`이고 TRUE가 길이·빈도·site 수·state bits를 맞춘
SHUFFLE/TOKEN보다 `>=0.03 BPC`여야 block law나 다른 State를 사전등록할 수 있다.

## 1차 자료

- Airoldi et al., Mixed Membership Stochastic Blockmodels, JMLR 2008:
  https://www.jmlr.org/beta/papers/v9/airoldi08a.html
- Fu, Song & Xing, Dynamic Mixed Membership Blockmodel, ICML 2009:
  https://www.cs.cmu.edu/~epxing/papers/2009/fu_song_xing_icml09.pdf

