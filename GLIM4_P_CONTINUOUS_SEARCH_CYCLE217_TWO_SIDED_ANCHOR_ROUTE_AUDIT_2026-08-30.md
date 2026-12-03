# GLIM4-P 연속탐색 Cycle 217 — 양방향 anchor route 식별조건 감사

날짜: 2026-08-30  
판정: `NEW_NECESSARY_ROUTE_CONDITION__TWO_SIDED_EXCLUSIVE_ANCHORS__NO_NATURAL_GLIM_WITNESS_YET`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문

Cycle216까지 남은 빈칸은 raw GLIM source와 later query를 같은 relation row로 보내는 `Gather`다.
이번에는 anchor-word, anchored discrete factor, block-MDP의 실제 성공조건이 그 주소를 관측에서
태어나게 하는지 감사한다.

## 문헌의 성공원인

### anchor-word topic recovery

Arora et al.의 separability 조건에서는 각 topic `z`에 오직 그 topic에서만 나오는 anchor word가 있다.
그 anchor의 정규화 co-occurrence row는 topic별 future law가 되고, 다른 word row는 anchor row의
convex combination으로 복원된다. 즉 성공원인은 이름이 아니라 다음 exclusive observation이다.

```text
P(Z=z | anchor_z) = 1
```

하지만 실제 알고리즘은 word-word co-occurrence matrix의 행을 벡터로 만들고 simplex vertex, 거리,
convex coefficient를 계산한다. 이는 raw GLIM literal 장부의 효율화 아이디어는 주지만 비벡터 route는 아니다.

### anchored discrete factor analysis

Halpern et al.은 latent variable마다 sole-parent observed variable인 anchor를 요구한다. 논문은 anchor identity를
domain expert가 입력하는 semi-supervised 설정이며, anchor noise rate도 알려지거나 추정 가능해야 한다.
따라서 latent 구조의 복원은 가능하지만 relation address가 passive text에서 자생한 것은 아니다.

### block-MDP decoder

Du et al.의 block structure에서는 observable context support가 latent state별로 겹치지 않아 각 context가
생성 state를 유일하게 결정한다. 이 조건 아래 perfect decoder가 존재한다. 그러나 level/action/episode와
disjoint-support 생성가정이 먼저 주어지고, decoder 학습은 regression/clustering을 쓴다.

세 계열의 공통 성공원인은 다음이다.

```text
latent relation마다 다른 relation과 섞이지 않는 observable witness가 먼저 존재한다.
```

## GLIM route에 필요한 강화 — one-sided anchor로는 부족

topic anchor 하나는 occurrence를 latent class로 쓰는 데 도움을 주지만, 나중 query가 어느 과거 row를
읽어야 하는지는 정하지 않는다. Cycle120의 connector도 같은 한계를 보였다. GLIM Gather에는 relation `z`마다
두 위치에서 재현되는 witness가 필요하다.

```text
source anchor A_z:  Write 시점에 relation class z를 유일하게 식별
query  anchor B_z:  later Read 시점에 같은 z를 유일하게 식별
match law M:        M(A_z) = M(B_z) = route_z
```

이를 `two-sided exclusive anchor` 조건으로 고정한다.

```text
1. exclusivity: A_z와 B_z가 다른 relation class와 겹치지 않는다.
2. observability: 둘 다 target 전에 raw legal GLIM prefix에서 계산된다.
3. matchability: 외부 parse/schema/vector 없이 같은 route ID가 재생성된다.
4. coverage: 이 route가 natural nonlocal legal-choice mass >= 5%를 덮는다.
5. ownership: TRUE가 길이·빈도·support·장부 bits를 맞춘 SHUFFLE/TOKEN보다 >= 0.03 BPC다.
```

이 조건이 있으면 exact relation 장부를 전수 scan하지 않고 inverted posting으로 읽을 수 있다. 없으면
one-sided anchor는 topic/class compressor이고, later query는 별도 relevance 기관을 요구한다.

## 최선형 GLIM 이식과 환원

```text
State:
  raw GLIM anchor literals, anchor별 future-law count, route posting, exception value ledger.

Write(address,value):
  A_z가 닫히면 route_z posting에 value/evidence를 기록.

Compose:
  fixed anchor law 아래 count와 posting을 collision-free union하고 boundary anchor만 replay.

Read(query,state):
  B_z에서 같은 route_z를 재생성해 그 posting만 Gather하고 posterior를 Aggregate.

Credit:
  prequential legal next-bit NLL + anchor law bits + posting bits + exception bits.

LegalOutput:
  GLIM-C가 illegal branch=0과 합법 질량합=1을 보장.
```

그러나 현재 raw text에서 `A_z,B_z,M`을 얻는 방법은 모두 기존 계열로 환원된다.

| 방법 | 환원 |
|---|---|
| exact 동일 literal을 양쪽에 요구 | exact-match cache / repeated-entity posting |
| future count row가 같은 anchor를 묶음 | CSSR·causal-state / topic co-occurrence vector |
| connector·case marker를 anchor로 지정 | supplied linguistic schema 또는 Cycle120 one-sided edge |
| 모든 source-query pair에서 순수 anchor 탐색 | quadratic relation ledger / data mining |
| learned similarity로 A와 B를 맞춤 | embedding/vector route |

따라서 two-sided anchor는 완성 알고리즘이 아니라, route가 실제로 태어났는지를 판별하는 더 날카로운
필요조건이다.

## 글림 근본·형식·공학 판정

```text
근본 구조:
  anchor 후보는 token ID가 아니라 raw GLIM signed literal과 초중종 legal boundary를 보존해야 한다.

형식:
  exclusive witness가 있으면 latent label permutation과 관계없이 route partition을 관측으로 식별할 수 있다.
  one-sided witness만 있으면 selective inverse Read는 식별되지 않는다.

공학:
  route가 생긴 뒤에는 packed anchor dictionary + succinct posting + compressed value ledger로 구현 가능하다.
  co-occurrence matrix, all-pair mining, posting 총 bits는 파라미터 밖으로 숨기지 않는다.

GLIM 고유분:
  canonical proper-part가 A_z/B_z의 exclusivity 또는 matchability를 controls보다 싸게 만드는 부분.

generic 부분:
  anchor assumption, count row, simplex/block decoder, posting list.
```

## 판정

```text
맞음:
  anchor 같은 배타적 관측은 vector 없이도 relation address를 유일하게 만드는 충분한 단서가 될 수 있다.
  학습기=route, 장부=value/exception 분리와 정확히 맞는다.

틀림:
  topic anchor 하나만 찾으면 source와 later query의 공동주소가 자동으로 생긴다.
  anchor-word 알고리즘이 raw GLIM bit-native 비벡터 learner다.

미확인:
  자연 GLIM bitstream에 mass >=5%인 two-sided exclusive anchor가 존재하고,
  canonical proper-part가 matched controls보다 route당 bits와 BPC를 함께 줄이는지.
```

따라서 anchor/topic/block 코드를 열지 않는다. 다음 문헌·자연자료 감사는 `A_z,B_z,M` 셋을 실제로
동시에 주는 observable paired event만 대상으로 한다. 표면 anchor 하나만 주는 후보는 즉시 닫는다.

## 1차 출처

- Arora et al., *A Practical Algorithm for Topic Modeling with Provable Guarantees*:
  https://proceedings.mlr.press/v28/arora13.html
- Halpern et al., *Anchored Discrete Factor Analysis*:
  https://arxiv.org/abs/1511.03299
- Du et al., *Provably Efficient RL with Rich Observations via Latent State Decoding*:
  https://proceedings.mlr.press/v97/du19b.html
- Jedra et al., *Nearly Optimal Latent State Decoding in Block MDPs*:
  https://proceedings.mlr.press/v206/jedra23a.html

## 내부 경계

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE103_SELF_SUPERVISION_IDENTIFIABILITY_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE120_CONNECTIVE_RELATION_MEMORY_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE128_HBR_BLOCK_RELATION_CANDIDATE_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE176_OCCURRENCE_MIXED_MEMBERSHIP_BLOCK_STATE_REDUCTION_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE204_RECENT_SYMBOLIC_RETRIEVAL_IDENTIFICATION_AUDIT_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE214_EXPLICIT_LEDGER_NECESSITY_AND_GATHER_AGGREGATE_SPLIT_2026-08-30.md`
