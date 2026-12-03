# GLIM4-P 연속탐색 Cycle 233 — 문맥 양방향 실행·왕복 credit 반복차단

작성일: 2026-08-30  
판정: `BLOCKED_REPEAT__CYCLE_CONSISTENCY_VALIDATES_INVERTIBILITY_BUT_CANNOT_IDENTIFY_SEMANTIC_PAIRING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU_EXPERIMENT = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 질문

source 문맥에서 forward 실행 `F`, query 문맥에서 inverse 실행 `G`를 동시에 배우고
`G(F(x))=x`, `F(G(y))=y`를 강제하면 raw GLIM bit만으로 올바른 비국소 의미관계를
식별할 수 있는지 감사한다.

## 형식 반례

크기가 같은 유한 관측집합 `X,Y`에 대해 임의의 전단사 `pi:X->Y`와 역함수 `pi^-1`는

```text
pi^-1(pi(x)) = x
pi(pi^-1(y)) = y
```

를 정확히 만족한다. 따라서 roundtrip loss 0은 **서로 역인 대응**만 보장하며, 그 대응이
자연어의 올바른 의미쌍인지 선택하지 못한다. GLIM proper-part를 입력으로 써도 동일하며,
TOKEN ID를 임의 치환한 전단사도 같은 검사를 통과한다.

올바른 `pi`를 고르려면 paired occurrence, 의미보존 prior, 분포구조, parser/schema 또는
next-choice 예측차가 추가로 필요하다. 앞의 네 가지는 각각 relation ledger·supplied law·topic/vector
factor·parse ledger로 돌아가고, 마지막은 Cycle89/103의 predictive quotient 또는 기존 next loss다.

## 성공 원인과 GLIM 경계

- CycleGN은 cycle loss만으로 입력=가짜 label=출력인 trivial solution과 loss 0에 수렴했고,
  실제 번역 방향은 Transformer MLM 사전학습의 언어 prior로 열었다.
- Locatello 등의 비식별성 결과도 관측분포만으로 의미 factor를 고르는 데 model/data inductive bias가
  필요함을 보인다. 이는 모든 symbolic learner 불가능 정리가 아니라 이번 무prior 주장을 닫는 경계다.
- GLIM3_476P 자연 양방향 가림복원은 main `6.38086 BPC`, control `6.41309 BPC`, accuracy `0.1875`로
  직접관문 실패였다. 같은 정보로 왕복 배선만 바꾸는 후속은 새 가설이 아니다.

1차 문헌:

- https://aclanthology.org/2024.wmt-1.10/
- https://proceedings.mlr.press/v97/locatello19a.html

## 여섯 메커니즘

```text
State:
  forward law F, inverse law G, provenance/exception ledger.

Write:
  raw candidate 대응을 F/G에 기록한다. 어떤 pair를 쓸지는 cycle loss가 결정하지 못한다.

Compose:
  F와 G의 함수합성 및 exception union은 가능하다.

Read:
  F 또는 G로 반대편 값을 복구한다. 올바른 semantic row라는 보장은 없다.

Credit:
  next-choice NLL + cycle loss + MDL은 계산 가능하다.
  cycle 항은 inverse coherence만 검사하고 pair birth에는 신호를 주지 않는다.

LegalOutput:
  GLIM-C legal branch scoring을 붙일 수 있으나 semantic pairing 식별과 독립이다.
```

## 근본·형식·공학 판정

```text
맞음:
  roundtrip은 저장된 forward/inverse rule의 무손실성·일관성 검사로 유용하다.

틀림:
  완전한 cycle consistency가 올바른 의미쌍을 스스로 식별한다.
  raw GLIM bit 입력이라는 사실이 permutation ambiguity를 없앤다.

미확인:
  자연 원문에 함께 나타나는 세 개 이상의 독립 관측이 paired label 없이
  shared discrete relation을 식별하고 next-choice를 개선할 수 있는가.
```

이 안은 Cycle14 lens와 Cycle103 self-supervision의 동일 불변량이며 새 가설이 아니다.
왕복 loss·가중치·탐색폭 튜닝은 열지 않는다. 다음 탐색은 단순 두-view inverse가 아니라
`세 독립 관측의 joint law`가 permutation 외에는 relation state를 식별하는지 감사한다.
