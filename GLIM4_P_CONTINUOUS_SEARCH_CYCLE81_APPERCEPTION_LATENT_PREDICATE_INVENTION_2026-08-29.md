# GLIM4-P 연속탐색 Cycle 81 — Apperception 잠재 술어·관계 발명 환원

## 활성 GOAL 카드

```text
활성 GOAL:
  GLIM bit가 vector 전처리에서 사라지지 않고, raw occurrence에서 동적 관계와 query를
  자생시켜 일반 next-choice prediction을 수행하는 무벡터 GLIM-P.

이번 문헌 질문:
  주어진 edge를 refinement하는 Cycle 80을 넘어, 관측되지 않은 predicate·object·relation을
  symbolic loss와 일관성만으로 실제 발명하는 비벡터 연산이 존재하는가?

실행 경계:
  이론 환원만 수행. 코드·학습·GPU 없음.
```

## 새로 확인된 양성

Evans 등의 Apperception Engine은 이산 sensory sequence를 설명하는 작은 Datalog 인과이론을
ASP로 합성한다. 단순히 주어진 edge를 정제하지 않고 다음을 공동 탐색한다.

- 관측되지 않은 unary predicate와 상태
- 관측되지 않은 object
- object 사이의 binary relation
- static rule, causal rule, exclusion constraint

이론은 관측 trace를 설명하면서 spatial, conceptual, static, temporal의 네 unity 조건을
만족해야 한다. 논문 ablation에서는 각 unity 조건 제거 시 성능이 저하됐다.

근거: https://arxiv.org/abs/1910.02227

이는 Cycle 80 RCR과 달리 **edge type과 latent state 자체의 발명**을 실제 연산으로 보인
비동형 양성이다.

## 정확한 한계

논문의 입력은 raw bitstream이 아니라 이미 `p(a)`, `r(a,b)`로 이산화되고 sensor/object/type가
부여된 ground atom이다. 현재 구현의 transition은 결정론적이며, 실험 sequence는 300 bits
미만이다. Table 4의 평균 입력은 28.4~266 bits이고 memory는 473.2~3767.7 MB였다. 각 문제는
최대 4시간 제한으로 실행됐다. 저자도 조합 탐색 때문에 small-to-medium 문제로 제한된다고
명시한다.

따라서 다음은 논문이 증명하지 않는다.

- raw GLIM occurrence에서 sensor/object/predicate scope를 자생시키는 법
- 자연어의 다중 정답·확률적 next-choice를 다루는 Credit
- 1M/10M/50M corpus에서 증가하는 invented theory를 증분 유지하는 비용
- Transformer 또는 matched TOKEN/SHUFFLE 대비 자연어 성능

## GLIM 환원 후보

```text
State:
  H=(type, object, invented predicate, static/causal rule, constraint)와 exact episodic ledger D.

Write(address,value):
  GLIM-C가 만든 legal choice event·boundary·canonical HAS_PART atom을 D에 기록하고,
  기존 H가 설명하지 못한 반복 counterexample에서만 새 predicate/relation clause를 제안.

Compose(S_A,S_B):
  두 ledger의 union과 boundary atom 뒤, 공유 clause를 least-fixed-point로 재적용.

Read(query,state):
  현재 base atom을 만족하는 causal/static rule의 exact proof를 index로 join하여
  legal successor count를 반환.

Credit:
  exact trace consistency 대신 prequential next-choice NLL + rule/object/ledger MDL.
  새 술어는 서로 다른 문서에서 residual loss를 반복 감소시킬 때만 유지.

LegalOutput:
  모든 rule conclusion을 GLIM-C의 현재 legal choice mask 안에서만 공동 정규화.
```

## 기존 CBPD와의 비동형 감사

| 비교축 | CBPD | Apperception 축 |
|---|---|---|
| 관계 형식 | 미리 정한 proof template/path | latent predicate·object·relation도 탐색 |
| 전역 제약 | raw leaf provenance | whole-trace unity와 exclusion |
| 동역학 | next residual proof | persistent object의 causal state law |
| 새 핵심 연산 | 없음 | abductive predicate/object invention |

따라서 이름만 바꾼 CBPD는 아니다. 하지만 GLIM에 옮길 때 unity를 `문자열 연결됨`이나
`legal bit임`으로 두면 모든 trace가 자명하게 통과하여 GLIM-C 또는 proof-ledger로 다시
퇴화한다. 자연어에서 비자명한 unity predicate가 아직 없다.

## 여섯 메커니즘 판정

| 항목 | 판정 |
|---|---|
| State | symbolic theory+ledger로 명시 가능 |
| Write | supplied atoms에서는 가능; raw GLIM predicate scope birth는 미해결 |
| Compose | Datalog fixed point로 가능; theory 간 충돌·증분 재탐색 비용 미해결 |
| Read | grounded query 이후 exact proof join 가능; query grounding 미해결 |
| Credit | 결정론 consistency/MDL은 확인; 자연어 확률 NLL 확장은 미검증 |
| LegalOutput | GLIM-C로 보장 가능 |

## 근본·형식·공학 카드

- 근본 구조: raw GLIM은 lossless executable code이며 의미 sensor/object annotation이 아니다.
- 형식 계약: invented predicate는 base GLIM atom으로 끝나는 proof와 left-inverse query를 가져야 한다.
- 공학 비용: learned parameter는 작은 rule bank가 될 수 있지만 ASP 전역합성은 이미 300 bits 미만에서도 GB급이다.
- 성공 원인: 관계를 미리 고정하지 않고, 잠재 구조가 전체 trace를 한 법칙으로 설명하게 강제한다.
- 실패 이전 방지: 기존 path 폭·hash·morphology 튜닝이 아니라 latent ontology birth 자체가 새 축이다.
- 미확인 핵심: 자연어 next-loss가 비자명하고 재사용 가능한 GLIM-native unity를 제공하는가.

## READY 사전관문

다음 종이 증거 전에는 구현하지 않는다.

```text
1. base atom은 GLIM-C legal choice/boundary/HAS_PART만 사용한다.
2. invented predicate 하나의 grounding과 inverse Read를 완전한 예제로 보인다.
3. 같은 predicate가 둘 이상의 자연 문서에서 발생하며 적용질량 >=5% 가능성을 보인다.
4. 그 predicate가 local context로 환원되지 않는 이유를 반례로 보인다.
5. TRUE에서만 성립하고 matched SHUFFLE/TOKEN에서는 붕괴해야 하는 구조적 이유를 보인다.
6. 전역 ASP 대신 append-only ledger+bounded clause update의 비용식을 제시한다.
```

## 판정

`NOVEL_POSITIVE_AXIS__BLOCKED_ON_GLIM_NATIVE_UNITY_AND_SCALE`.

관측되지 않은 관계 자체를 발명하는 무벡터 연산은 실제로 존재하므로 Cycle 80의 고정-edge
막힘은 처음으로 넘었다. 그러나 현재 성공 원인은 강한 ground-atom ontology, 결정론, 아주 짧은
trace에 묶여 있다. GLIM natural next-choice용 unity와 query grounding이 나오기 전에는
`READY_FOR_APPROVAL`이 아니며 코드·학습·GPU를 금지한다.
