# GLIM4-P 연속탐색 Cycle 234 — 세-view 이산 관계법칙 식별·장부압축 경계

작성일: 2026-08-30  
판정: `NEW_USEFUL_COMPRESSION_BOUND__THREE_VIEW_IDENTIFIES_A_FINITE_LAW_FROM_ALIGNED_TRIPLES__DOES_NOT_BIRTH_RELATION_SITES_OR_INSTANCE_ROUTES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU_EXPERIMENT = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 핵심 양성

정렬된 세 이산 관측 `A,B,C`가 숨은 관계형 `Z in {1..K}` 아래 조건부 독립이면

```text
P(a,b,c) = sum_z pi_z P(a|z) P(b|z) P(c|z)
```

이다. 각 view의 conditional-mean matrix가 full column rank이고 component weight가 양수인
표준 three-view 조건에서는 2·3차 observable moment로 세 factor를 latent label permutation까지
복구할 수 있다. 두-view 왕복과 달리 임의 전단사가 모두 허용되는 것이 아니라 joint tensor의
rank-1 분해가 공통 component를 묶는다.

1차 문헌:

- https://proceedings.mlr.press/v23/anandkumar12/anandkumar12.pdf
- https://www.jmlr.org/beta/papers/v15/anandkumar14b.html

## 장부 절감식

view alphabet 크기를 `d_A,d_B,d_C`, 표본 수를 `N`이라 하면 full joint count 장부 상한은

```text
B_full ~= d_A d_B d_C log2(N+1)
```

이다. `K`-component law와 sparse residual만 저장하면 정밀도 `p` bit에서

```text
B_law ~= K(d_A+d_B+d_C+1)p
B_total = B_law + B_residual + B_route/value
```

가 된다. `K << min(d_A d_B, d_C)`이고 residual이 작을 때 학습기=공유 법칙,
장부=값·예외라는 사용자의 분리가 실제 압축이 된다. Read도

```text
P(c|a,b) proportional sum_z pi_z A[a,z] B[b,z] C[c,z]
```

라서 branch당 `O(K)`다.

단, 이는 확률모형 압축이다. 일반 count tensor를 exact하게 줄인다는 보장은 없고 factor 값은
실수 확률표다. embedding lookup은 아니지만 계산은 matrix/tensor factorization과 `K`차 posterior를 쓴다.

## GLIM에 대입했을 때의 세 경우

### 1. 같은 글자의 초성·중성·종성/phase를 세 view로 사용

canonical GLIM 구조는 직접 남지만 배우는 것은 local form class다. `Z`가 충분히 커지면 글자/TOKEN
identity를 재현하고, 작으면 Cycle210의 literal latent class다. 비국소 instance route가 아니다.

### 2. 인접 과거·현재·다음 legal choice를 세 view로 사용

항상 aligned sample을 만들 수 있지만 latent-class next predictor, HMM/WFA 또는 topic/count mixture다.
Cycle176·210·228의 finite relation-type Aggregate와 같은 상태 불변량이다.

### 3. 과거 source·현재 query·future value를 세 view로 사용

목표에는 가장 가깝지만 `source와 query가 한 relation event다`라는 aligned triple이 먼저 필요하다.
fixed window면 co-occurrence ledger, parser/schema면 supplied relation, all-pair면 quadratic ledger다.
즉 three-view 학습기는 주어진 relation site의 법칙을 압축하지만 site와 inverse route를 만들지 않는다.

또한 `C`를 arbitrary lexical value ID로 두면 `K*d_C` value emission 표가 다시 커진다. `C`를 작은 legal
bit branch로 두면 예측은 싸지만 과거 arbitrary value의 selective Read는 보존하지 못한다.

## 여섯 메커니즘

```text
State:
  pi와 세 sparse conditional count/probability table + residual/value ledger.

Write(address,value):
  이미 aligned된 (a,b,c) sufficient count를 갱신한다.
  alignment와 instance address는 외부에서 공급된다.

Compose:
  raw sufficient counts는 segmentwise addition 가능하다.
  fitted factor의 온라인 합성은 일반적으로 global refit 없이 exact하지 않다.

Read(query,state):
  관측 a,b에서 K component를 합산해 legal c를 예측한다.
  같은 type의 여러 active occurrence 중 특정 value row는 고르지 못한다.

Credit:
  prequential next-choice NLL + law bits + residual bits + route/value ledger bits.

LegalOutput:
  C를 GLIM-C의 현재 legal branches로 제한해 정확히 normalize할 수 있다.
```

## 근본·형식·공학 판정

```text
맞음:
  세 독립 관측은 두-view cycle보다 강하고 finite latent law를 식별할 수 있다.
  이미 정렬된 relation event에서는 큰 joint 장부를 작은 law+residual로 줄일 수 있다.

틀림:
  three-view factorization이 raw stream에서 source-query relation site를 발명한다.
  tensor를 bit table이라 부르면 vector/tensor 계산이 사라진다.
  finite type posterior가 arbitrary past value의 instance-level Gather를 대신한다.

미확인:
  raw GLIM proper-part 자체가 target 전에 관측되는 고질량 aligned three-view relation site를 제공하고,
  TRUE가 matched SHUFFLE/TOKEN보다 total bits와 BPC를 함께 줄이는가.
```

따라서 tensor rank·K·정밀도 튜닝은 열지 않는다. 이 결과는 완성 후보가 아니라 다음 후보의 장부압축
부품으로만 보존한다. 다음에는 **전수 pair 열거 없이 aligned relation site를 출생시키는 streaming
delimiter/interval law**가 canonical GLIM 실행구조에서 가능한지 감사한다.
