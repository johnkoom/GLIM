# GLIM4-P 연속탐색 Cycle 174 — 정확 온라인 삭제의 predictive-congruence 동치와 근사 보존 폐쇄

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
  문자에서 직접 나온 GLIM bit와 합법 실행 계보를 보존하면서 동적 관계를 쓰고,
  합성하고, 현재 query로 선택 읽는 GLIM 고유 일반 예측기관.

현재 병목:
  teacher/vector/full ledger 없이 raw GLIM state만으로 관계정보의 보존·삭제를 결정하는 법이 없다.

이번 직접 메커니즘:
  Cycle173의 online erasure certificate가 기존 predictive quotient와 정말 비동형인지 정리로 판정한다.

직접 판정값:
  exact update/read 보존, right-congruence 여부, inverse-query 정보하한,
  matched TRUE/SHUFFLE/TOKEN에서 새 canonical 소유 예측의 존재.

범위 보존:
  long-context 응용 성능이나 cache 절약을 새 목표로 바꾸지 않는다.
```

## 정리 — exact online erasure는 predictive right congruence다

legal GLIM event alphabet을 `Sigma`, history를 `h`, 상태 encoder를 `E`, online update를 `W`,
next-event read를 `R`라 하자.

```text
E(hx) = W(E(h), x)
P(. | h) = R(E(h))
```

두 history `h1,h2`를 안전하게 같은 상태로 줄였다고 하자.

```text
E(h1) = E(h2)
```

그러면 모든 legal suffix `z=x1...xk`에 대해 update의 결정성으로

```text
E(h1 z) = E(h2 z)
```

이고, Read 보존 때문에

```text
P(. | h1 z) = P(. | h2 z)
```

이다. 따라서 삭제가 허용하는 동치관계는 오른쪽 합동이며 미래 predictive behavior를 보존한다.
반대로 이런 right congruence의 동치류를 상태로 삼으면 exact online reduction이 가능하다.

즉

```text
exact online erasure certificate
  <=> 미래 residual predictor가 같은 history의 predictive quotient certificate
```

이다. 최소상태를 택하면 Myhill-Nerode/causal-state형 predictive quotient이며 Cycle16·89·114의
상태대수와 같다. `삭제`라는 동사는 새로운 기억매질을 만들지 않는다.

## inverse Read 정보하한

현재 또는 미래 query 집합 `Q`가 `N`개의 독립 relation value를 구별해야 한다고 하자. 서로 다른
두 value assignment를 같은 reduced state로 합치면 그 둘을 구별하는 query의 답이 같아져 exact Read가
깨진다. 따라서 state는 query-relevant conditional information을 최소한 보존해야 한다.

```text
bits(State) >= H(relation values | shared law, query side information)
```

reversible decoder `D(E(h))=h`를 요구하면 `E`는 injective여야 하므로 정보는 삭제되지 않는다.
latent token, external index, decoder parameter, witness 중 어디엔가 원문 구별정보가 이동한다.

## 세 종이후보 환원

### A. exact proof-carrying erasure

```text
State:       raw GLIM proof tape의 certified normal form
Write:       새 literal append 뒤 equivalence proof가 있는 span만 삭제
Compose:     N(N(A) ++ N(B)) = N(A ++ B)
Read:        모든 legal suffix의 next distribution과 inverse query를 exact 보존
Credit:      proof-valid rewrite만 허용
LegalOutput: GLIM-C exact normalize
```

위 정리에 의해 proof가 증명해야 하는 내용 자체가 predictive right congruence다. finite quotient면
Cycle16/CSSR, history-specific proof면 proof ledger, rewrite search면 program/grammar search로 환원된다.

### B. reversible raw-bit capsule

R3Mem처럼 압축 상태에서 원문을 역복원하면 evidence preservation에는 양성이다. 그러나 확인된 구현은
virtual memory embedding과 Transformer의 forward/backward model을 쓴다. 무벡터로 바꿔도 exact raw
복원 capsule은 injective code 또는 외부 residual ledger라 정보하한을 피하지 못한다.

### C. expected-loss contribution pruning

O'Connor와 Andreas는 중·장거리 문맥에서 문장 내 순서를 섞거나 명사 외 단어를 지워도 usable
information 손실이 15% 미만이라고 보고했다. StateLM도 delete/index/note 도구를 학습해 active context를
줄이는 양성을 보였다.

하지만 이는 특정 분포·task에서의 근사 보존이다. raw next-loss로 merge를 허용하면 목적은

```text
expected predictive regret + memory rate
```

가 되어 Cycle16 predictive rate-distortion으로 돌아간다. fixed eviction은 cache, contribution score는
Credit만 제공하며 relation address/value와 inverse query를 만들지 않는다. StateLM의 실제 selector도
pretrained LLM, curated training/RL, external index와 note store를 사용한다.

## 근본 구조·형식·공학 카드

```text
근본 구조:
  raw GLIM bit와 legal branch는 exact proof의 leaf로 남을 수 있으나 의미 동치 자체를 공급하지 않는다.

형식 계약:
  exact Compose와 모든 suffix 보존을 함께 요구하면 right congruence가 강제된다.
  reversible Read를 요구하면 encoder injectivity와 정보하한이 강제된다.

공학 경로:
  approximate pruning은 context·연산을 줄일 수 있지만 삭제검사, residual, index, decoder 비용을
  포함한 same-device total cost가 필요하다.

generic 부분:
  predictive equivalence, rate-distortion, cache policy, Transformer selector, reversible decoder.

GLIM 고유분:
  legal execution/provenance leaf와 local form sharing뿐이며 새 nonlocal relation law는 발견되지 않았다.

미확인 주장:
  natural nonlocal relation에서 canonical GLIM proper-part가 matched controls보다 predictive quotient나
  exception MDL을 >=0.03 BPC 줄이는 법칙이 존재한다.
```

## 판정

```text
맞음:
  natural language의 먼 문맥은 상당 부분 근사 삭제해도 예측정보가 유지될 수 있다.
  exact 삭제 가능 여부는 증명 가능한 상태 성질로 적을 수 있다.

틀림:
  exact online erasure가 predictive quotient와 다른 네 번째 기억대수다.
  reversible compression이 query-relevant 정보량 자체를 없앤다.
  pruning Credit가 address/value/query birth까지 자동으로 만든다.

미확인:
  canonical GLIM proper-part가 자연 비국소 predictive equivalence를 controls보다 더 짧게 만드는가.
```

최종 판정은

`NO_NEW_HYPOTHESIS__EXACT_ONLINE_ERASURE_IS_PREDICTIVE_RIGHT_CONGRUENCE__REVERSIBLE_MEMORY_MOVES_INFORMATION__APPROXIMATE_PRUNING_REDUCES_TO_RATE_DISTORTION_OR_CACHE`

이다. code/CPU/GPU는 열지 않는다.

## 다음 비동형 조건

다음 입력은 삭제 정책이 아니라 **저장된 여러 raw relation fact를 작은 법칙으로 재생성**하는 증거여야 한다.
구체적으로 같은 natural nonlocal target과 같은 학습·search·total-MDL 예산에서

```text
K(relation residual | canonical GLIM executable law)
  + K(canonical law)
  < K(relation residual | matched SHUFFLE/TOKEN law)
    + K(control law)
```

가 적용질량 `>=5%`, held-out 증분 `>=0.03 BPC`로 먼저 성립해야 한다. 그때만 그 law를
State/Write/Compose/Read/Credit/LegalOutput로 사전등록한다.

## 1차 자료

- O'Connor & Andreas, ACL 2021: https://aclanthology.org/2021.acl-long.70/
- R3Mem, ACL Findings 2025: https://aclanthology.org/2025.findings-acl.235/
- StateLM, ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/hash/8c54e9bfed4119c873f575d1d1e2f0a0-Abstract-Conference.html

