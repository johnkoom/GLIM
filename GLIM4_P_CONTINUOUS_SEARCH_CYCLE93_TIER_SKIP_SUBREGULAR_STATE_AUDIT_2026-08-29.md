# GLIM4-P 연속탐색 Cycle 93 — tier-skip subregular state 감사

> 후속 교정: Cycle97에서 이 상태는 fixed surface lag와는 다르지만 상태 수가 유한한
> structured DFA quotient임을 확인했다. 일반 GLIM-P의 비동형 기억대수로는 승격하지 않는다.

작성일: 2026-08-29  
대상: `GLIM4-P/RAPI`  
상태: `NEW_DISTANCE_INVARIANT_FOUND__FINITE_FEATURE_STATE_AND_NATURAL_MASS_BLOCK_READY`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 후보 원리

Tier-Based Strictly Local(TSL) grammar는 입력의 모든 symbol을 보존하지 않고, projector `pi`가
관련 있다고 정한 symbol만 tier에 남긴 뒤 그 tier의 최근 `k-1`개 사건만 상태로 유지한다.

```text
tau_t = suffix_(k-1)( pi(x_1) ... pi(x_t) )

if pi(x_t) = epsilon:
  tau_t = tau_(t-1)
else:
  tau_t = suffix_(k-1)(tau_(t-1) ++ pi(x_t))
```

따라서 관련 모음 사이에 자음이나 다른 음절이 임의로 많이 끼어도 상태크기는

```text
(k-1) * ceil(log2(|T|+1)) bits
```

로 거리와 무관하다. 이것은 fixed surface lag를 늘리는 방식과 다르며, “마지막 관련
GLIM 사건”이라는 명시적 상태 불변량을 제공한다.

## 문헌상 양성

- TSL은 자연언어의 일부 장거리 phonotactic generalization을 모델링한다.
- TSL2는 positive data에서 non-enumerative하게 학습 가능하고, 후속 연구는 일반 TSL을
  online으로 효율적으로 학습하는 해석을 제시했다.
- input-sensitive multi-tier 확장은 local/nonlocal phonotactic constraint의 상호작용을
  positive input에서 학습한다.
- probabilistic TSL은 Hungarian/Uyghur의 gradient blocking과 distance decay를 명시적 거리변수
  없이 표현한다.

즉 `관련 사건 projection -> 작은 tier state -> 먼 feature constraint` 자체는 존재하는
무벡터 장거리 성공원리다.

## GLIM에 직접 옮긴 여섯 메커니즘

GLIM-C가 각 bit의 초성·중성·종성 phase와 proper-part literal을 보존한다고 하자.

```text
State:
  finite projector pi, 최근 k-1 tier literal tau, weighted/prohibited tier factors G.

Write(address,value):
  새 proper-part literal이 pi를 통과하면 tau를 갱신하고,
  관측된 next legal branch의 tier factor count/weight를 갱신한다.

Compose:
  두 구간의 tier projection을 이어 붙이고 경계의 k-factor만 재계산한다.

Read(query,state):
  각 legal next branch를 pi에 통과시켜 tau와 만드는 factor의 허용도/weight를 읽는다.

Credit:
  LCC base 고정 뒤 normalized next-choice NLL + bits(pi,G) + MDL.

LegalOutput:
  tier score는 GLIM-C가 허용한 branch에만 더하고 전체 legal branch에서 exact normalize한다.
```

이 구조는 key set membership와 predictive value를 같은 작은 law `(pi,G)`로 정한다. 따라서
Cycle92의 arbitrary sparse-set 하한을 **법칙이 실제로 맞는 사건들에 한해** 피한다. inverse
query도 별도 key lookup이 아니라 현재 candidate branch가 tier factor를 완성하는지 계산한다.

## 기존 실패계열과의 비동형·동형 경계

### 다른 점

- Selective FAR Router는 고정된 먼 offset bit를 읽고 confidence로 켰다.
- TSL은 surface offset을 버리고 event-driven projector가 마지막 관련 feature만 운반한다.
- LCC/CTW는 모든 surface suffix별 row를 저장하지만 TSL은 작은 factor law만 저장한다.
- arbitrary register처럼 occurrence identity를 저장하지 않는다.

### 같은 한계

- TSL은 결국 finite-state/regular language이며 임의 entity-value binding을 보존하지 못한다.
- 같은 feature class의 두 occurrence를 구별하지 않으므로 coreference, predicate scope,
  crossing relation의 identity query를 할 수 없다.
- fixed compiler를 허용한 TOKEN model도 같은 projector를 실행할 수 있어 점근 표현력 분리는 없다.
- tier와 factor 수를 relation마다 늘리면 Boolean rule/program ledger로 돌아간다.

따라서 새 **거리 불변량**은 맞지만 일반 relation-state 대수까지 비동형인 것은 아니다.

## 자연 한국어 gate

한국어에서 direct GLIM ownership을 가질 수 있는 대표 tier는 중성의 밝음/어두움과
초·종성 feature다. 그러나 저장된 자연증거와 최신 corpus 연구는 다음 경계를 보인다.

```text
현대 한국어 일반 모음조화:
  약한 correlation, 제한된 productivity

의성·의태어 harmony/reduplication:
  GLIM-owned nonlocal law는 있으나 좁은 lexical subset

형태·접사 alternation:
  빈도는 있으나 local/boundary-supervised이고 Cycle25/74 계열

syntactic tier:
  tree/MG command string이 주어지면 agreement/island를 모델링하지만
  raw GLIM stream에는 tree event와 scope가 주어지지 않음
```

TSL learning guarantee도 target language가 해당 TSL class이고 positive string sample이
주어진 경우다. 자연 full-LM에서 projector를 발명해 BPC를 줄였다는 증거가 아니며, online
TSL 논문도 다른 constraint와의 상호작용에서 robustness 문제가 있음을 명시한다.

## matched 사전관문

실행을 열려면 문헌/기존 artifact에서 먼저 아래 하한을 만족해야 한다.

```text
train-only natural support >= 5%
surface distance >= 4 characters의 tier factor만 평가
same |T|, k, factor count, rule bits, legal-choice count
TRUE-SHUFFLE incremental >= 0.03 BPC
TRUE-TOKEN   incremental >= 0.03 BPC
fixed LCC base 위 tier module 단독 gain >= 0.05 BPC
```

현재 가장 가까운 stored far-bit 개입효과는 `+0.003492 choice-BPC`로 0을 걸쳤고, reusable
relation law ownership은 `+0.002122`뿐이다. 외부 TSL 결과도 자연 한국어 full-LM BPC나
matched random-code 결과를 제공하지 않는다. 사전관문은 실패다.

## 근본·형식·공학 판정

```text
근본:
  GLIM proper-part가 projector의 직접 literal이 될 수 있다.

형식:
  마지막 k-1 relevant event는 거리와 무관한 작은 장거리 불변량이다.

공학:
  table key 없이 작은 projector/factor bank로 membership와 value를 함께 계산한다.

한계:
  feature agreement만 보존하고 relation identity와 raw syntactic scope를 잃는다.
```

## 문헌

- Jardine & Heinz, `Learning Tier-based Strictly 2-Local Languages`, TACL 2016:
  https://transacl.org/ojs/index.php/tacl/article/view/694
- Lambert, `Grammar Interpretations and Learning TSL Online`, PMLR 2021:
  https://proceedings.mlr.press/v153/lambert21a.html
- Aksënova & De Santo, `Learning Interactions of Local and Non-Local Phonotactic Constraints`, 2021:
  https://research.google/pubs/learning-interactions-of-local-and-non-local-phonotactic-constraints-from-positive-input/
- Mayer, `Capturing gradience in long-distance phonology using probabilistic TSL grammars`, 2021:
  https://sites.socsci.uci.edu/~cjmayer/papers/cmayer_dissertation_final_2021.pdf
- Torres et al., `Modeling island effects with probabilistic TSL grammars over trees`, 2023:
  https://doi.org/10.7275/nz4q-6b09

## 판정

```text
맞음:
  TSL tier state는 고정 lag가 놓친 장거리 feature dependency를 작은 무벡터 상태로 보존한다.
  membership와 branch value를 하나의 symbolic law로 계산할 수 있다.

틀림:
  이것이 임의 의미관계나 occurrence identity를 보존한다.
  phonology/주어진 tree 성공이 raw full-LM natural gate를 이미 통과했다.

미확인:
  한국어 자연 원문에서 GLIM-owned tier의 비국소 적용질량과 증분 BPC가 gate를 넘는다.
```

최종 상태는
`FORMAL_MECHANISM_SURVIVES__NATURAL_OWNERSHIP_GATE_FAILS_BEFORE_CODE`.

코드·학습·GPU는 열지 않는다. TSL은 새 상태원리 후보로 보존하되, 다음 탐색은 이 projector가
형태음운을 넘어 raw occurrence identity까지 보존하도록 확장되는 문헌만 본다. 단순 k·tier 수
튜닝은 하지 않는다.

## 내부 근거

- `GLIM4_01_SELECTIVE_FAR_BIT_ROUTER_1M.json`
- `GLIM4_01_FIXED_STATE_GLIM_SEPARATION_NO_GO_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE25_MORPHOPHONOLOGICAL_REWRITE_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE38_PHONOSEMANTIC_LAW_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE74_MORPHOLOGICAL_ROLE_ADDRESS_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE86_NATURAL_CERTIFICATE_OWNERSHIP_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE92_EXACT_MEMBERSHIP_SET_BOUND_2026-08-29.md`
