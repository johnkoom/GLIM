# GLIM4-P 연속탐색 Cycle 128 — HBR 이산 블록 관계 rail 후보 감사

작성일: 2026-08-29  
후보명: `GLIM4-P/HBR` (`Hierarchical Block Relation`)  
판정: `NEW_NONEMBEDDING_RELATION_PRIOR_SURVIVES__PREREG_REQUIRED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = PENDING_PREREG
```

## 발견한 새 원리

지금까지의 희소 graph/RCR은 관측 edge나 그 이웃 signature를 저장·해시했을 뿐, 보지 못한
관계를 생성하는 법칙이 없었다. 확률 블록모형(SBM)은 다르다. node를 이산 block으로 묶고
block 사이 edge count를 공유해, 관측하지 않은 edge에도 posterior predictive probability를
부여한다.

```text
관측 graph A + block partition b + block-edge counts e
  -> P(unseen edge delta A | A)
```

Peixoto의 microcanonical nested SBM은 posterior 최대화와 description-length 최소화가 같은
목표가 되며, group 수와 계층도 비모수적으로 선택한다. relation마다 행을 따로 외우지 않고
`node->block`과 `block->block` 법칙으로 completion을 한다는 점에서 Cycle69의 무공짜 하한을
**stochastic-equivalence라는 명시적 자연 prior**로 깬다.

## 외부 성공원리

1. Gerlach·Peixoto·Altmann(2018)은 문서와 단어를 bipartite multigraph로 만들고 nested SBM으로
   단어·문서의 주제계층을 함께 찾아, 인공·실제 corpus에서 LDA보다 나은 statistical model
   selection을 보고했다. topic 수를 미리 정하지 않는다.
2. Hyland et al.(2021)은 word-document, metadata, directed hyperlink를 multilayer SBM 하나로
   결합했고, text layer가 partition 추론을 주도하며 missing-link prediction이 향상됨을 보였다.
3. Su(2011)의 soft class-based LM은 `P(w|h)=sum_c P(c|h)P(w|c,h)`로 1M-word WSJ에서
   Kneser-Ney 대비 상대 perplexity 22% 감소, 20M-word 음성인식에서 상대 WER 6% 감소를
   보고했다. 즉 이산 class rail이 실제 next-word loss를 줄이는 양성이 있다.

이 세 결과를 그대로 복사하지 않고, `GLIM form graph + causal context graph + block edge
completion + legal bit output`으로 결합한다.

## HBR의 두 rail

### Form rail — 절대 지우지 않는 raw GLIM

```text
word-form node w
  --FORM multiedge--> signed GLIM literal node (bit position, 0/1, C/J/T phase)
```

- `w`는 공백으로 닫힌 원문 span의 exact GLIM bit sequence다.
- 원문 bit, 문자경계, phase, source position, legal decode provenance를 보존한다.
- semantic block ID로 raw form을 대체하지 않는다.

### Relation rail — dense embedding 없는 이산 block law

```text
causal segment node d
  --SEEN_BEFORE--> word-form node w

partition b:
  word/document/form node -> nested discrete block IDs

statistics e:
  layer별 block-pair integer edge counts
```

현재 test segment의 node `d*`에는 오직 이미 본 prefix word만 연결한다. 다음 후보 `w`의
관계 점수는

```text
P(add edge (d*,w) | observed prefix graph)
```

의 posterior predictive likelihood다. 이는 document-prefix의 넓은 의미주제를 다음 word prior로
보내고, fixed local LCC가 순서·철자 likelihood를 맡는 two-rail 구조다.

## 여섯 메커니즘

```text
State:
  causal multilayer multigraph G, exact GLIM word nodes, nested block assignment b,
  layer별 block edge counts e, 현재 segment prefix와 현재 word bit-prefix.

Write(address,value):
  word가 legal close되면 raw word node와 FORM edge를 만들고, 현재 segment에 SEEN_BEFORE edge를
  추가한다. train-only MDL/posterior가 node block 이동과 계층을 선택한다.

Compose(S_A,S_B):
  raw graphs를 collision-free union하고 같은 문맥이면 boundary incidence를 더한 뒤,
  고정 seed·tie-break의 global minimum-description partition을 다시 계산한다.
  독립적으로 얻은 block label을 단순 연결하지 않는다.

Read(query,state):
  현재 prefix node와 후보 word node 사이의 새 edge likelihood를 posterior partition에 대해
  평균한다. 후보 word들의 exact GLIM code trie에서 현재 bit-prefix와 맞는 질량만 합산한다.

Credit:
  raw legal next-bit prequential NLL + graph/model description bits. topic/coherence 같은 응용점수는
  성공판정에 쓰지 않는다.

LegalOutput:
  HBR word prior를 fixed local predictor와 train-only mixture하고, 현재 GLIM prefix와 일치하는
  legal branch에서만 합산·정규화한다. 후보가 없으면 fixed local base로 완전 fallback한다.
```

## 기존 실패계열과의 비동형·동형 경계

| 기존 계열 | 같은 점 | 다른 핵심 |
|---|---|---|
| FCG/Cycle67 | raw graph와 큰 장부 | direct follower vote가 아니라 block law가 unseen edge probability 생성 |
| RCR/Cycle80 | 이산 node partition | 주어진 이웃의 exact hash가 아니라 lossy generative partition과 posterior completion |
| concept lattice/Cycle68 | relation 압축·역질의 | exact closure가 아니라 probabilistic stochastic-equivalence와 MDL |
| CSSR/HMM | 이산 predictive class | sequence history만의 finite quotient가 아니라 form·word·context의 multilayer 공동 partition |
| topic/class LM | block semantics와 word prior | raw GLIM bit provenance·legal bit output·matched code intervention이 없음 |

SEEN_BEFORE layer만 두고 FORM layer를 제거하면 generic topic/class LM이다. NEXT edge를 exact
context별로 늘리면 n-gram ledger다. 따라서 새 주장은 오직 다음 한 가지다.

```text
canonical GLIM form layer가 word/context block의 MDL partition을 바꾸고,
그 변화가 먼 prefix를 쓰는 next-bit prediction을 matched SHUFFLE/TOKEN보다 개선한다.
```

## vector 판정 교정

```text
맞음:
  dense word embedding, dot-product attention, hidden-state vector는 없다.
  raw GLIM node는 relation rail에서도 삭제되지 않는다.

틀림:
  수학적 vector/array가 전혀 없다.
  구현에는 block assignment 배열, probability table, BxB count matrix가 필요하다.
```

따라서 HBR의 의미는 `숫자를 전혀 안 쓴다`가 아니라 **단어를 dense embedding 하나로 치환해
GLIM bit를 버리지 않는다**는 것이다.

## 정보비용

관측 edge를 모두 저장하면 `O(E)` 장부다. fit 뒤 block predictor의 핵심 상태는 대략

```text
node memberships: O(N log B) bits
block relations:  O(B^2 log E) bits per layer
raw form dictionary: exact GLIM code lengths
```

이다. `B << N`이고 자연 graph가 block-compressible할 때 관계마다 별도 row를 두는 것보다 작다.
그 가정이 틀리면 MDL이 많은 block/예외를 요구하고 후보는 자동 탈락한다. 큰 raw training graph와
MCMC 시간도 공짜로 숨기지 않고 `D`, peak RAM, fit/read 시간을 따로 센다.

## 근본·형식·공학 판정

```text
근본 구조:
  exact word와 form edge의 leaf가 raw GLIM signed literal이며 legal output까지 provenance가 이어진다.

형식:
  stochastic block law는 observed edge union을 넘어 unseen edge distribution을 실제 정의한다.
  arbitrary relation 보장은 포기하고 자연 block-exchangeability 가정을 명시한다.

공학:
  sparse multilayer graph + integer counts + block IDs로 구현 가능하다.
  전역 MCMC/MDL, layer 불균형, OOV word-trie, partition 불안정이 주요 위험이다.
```

## 판정

```text
맞음:
  의미 찾기가 dense vector만 가능한 것은 아니다.
  hSBM은 raw co-occurrence graph에서 이산 topic/block과 unseen-link prior를 자생시킨다.

틀림:
  topic discovery 성공이 곧 next-bit 또는 GLIM 고유 승리다.
  block count table이 기억비용 0인 새 물질이다.

미확인:
  canonical FORM layer가 generic block LM 위에서 SHUFFLE/TOKEN 대비 nonlocal BPC를 줄인다.
```

HBR은 기존 저장 graph의 이름 변경이 아니라 `block generative completion`이라는 새 Read law를
갖는다. 다음 단계는 코드가 아니라 단 한 번의 1M CPU 반증계약을 먼저 잠그는 것이다.

## 문헌

- Gerlach, Peixoto, Altmann, `A network approach to topic models`, 2018:
  https://arxiv.org/abs/1708.01677
- Peixoto, `Nonparametric Bayesian inference of the microcanonical stochastic block model`, 2017:
  https://arxiv.org/abs/1610.02703
- Hyland et al., `Multilayer networks for text analysis with multiple data types`, 2021:
  https://link.springer.com/article/10.1140/epjds/s13688-021-00288-5
- Su, `Bayesian Class-based Language Models`, 2011:
  https://nuance1979.bitbucket.io/assets/pdf/yisu_icassp2011.pdf

## 내부 경계

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE67_SPARSE_RELATION_GRAPH_QUERY_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE68_SELF_DUAL_RELATION_QUERY_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE69_UNSEEN_EDGE_NO_FREE_LUNCH_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE76_MEMORY_BASED_GLIM_FEATURE_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE80_RELATIONAL_COLOR_REFINEMENT_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE124_SCRIPT_RELATION_TWO_RAIL_EVIDENCE_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE127_LEXICAL_STRATUM_TO_NONLOCAL_BRIDGE_AUDIT_2026-08-29.md`
