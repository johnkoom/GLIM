# GLIM4-P 연속 이론탐색 77차 — ordered subsequence kernel 환원

작성일: 2026-08-29  
상태: `POLYNOMIAL_IMPLICIT_FEATURES_VALID__PREDICTOR_IS_FAILED_KERNEL_REPAIR`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_77
```

## 후보

GLIM-C가 낸 typed choice literal 열에서 길이 `p`의 모든 ordered gapped subsequence를 비교해
과거 context exemplar를 고르고, 그 exemplar의 raw follower를 다음 legal branch에 투표시킨다.

Lodhi 등의 string subsequence kernel은

```text
Phi_u(x) = sum_{i:u=x[i]} lambda^span(i)
K_p(x,y) = sum_u Phi_u(x) Phi_u(y)
```

로 모든 길이 `p` subsequence의 inner product를 명시적 feature 열거 없이 동적계획으로
계산한다. feature 공간은 지수지만 kernel 계산은 다항시간이라는 점이 76차 feature 폭발의
수학적 우회처럼 보였다.

근거:

- https://jmlr.org/papers/v2/lodhi02a.html
- https://arxiv.org/abs/1502.07776

## 여섯 메커니즘 종이식

```text
State:
  raw GLIM context/follower exemplar 장부 D와 현재 context literal 열.

Write(address,value):
  address = 직전 literal context, value = 실제 다음 legal branch.

Compose(S_A,S_B):
  exemplar union + offset 보정 + prefix/suffix 경계 context 생성.

Read(query,state):
  normalized K_p(query,address) top-K exemplar의 follower 투표.

Credit:
  관측된 다음 branch로 직전 context exemplar를 즉시 label해 append.

LegalOutput:
  neighbor vote를 GLIM-C legal choice 안에서 정규화.
```

learned symbol embedding은 없고 각 match는 원 GLIM literal occurrence까지 추적할 수 있다.
따라서 단순히 `kernel은 vector space와 동형`이라는 이유로 탈락시키지는 않는다.

## 비동형성 검사

exact suffix와는 함수가 다르다. 끝 suffix가 전혀 같지 않아도 같은 ordered gapped literal을
가진 두 context는 이웃이 될 수 있다. bag overlap과 달리 subsequence 내부 순서도 보존한다.

그러나 가장 가까운 과거 계열은 suffix가 아니라 다음이다.

```text
GLIM4_01_BOOLEAN_RELATION_ATTENTION_KERNEL_1M
  current query literal relation
  x past candidate literal relation
  -> learned similarity kernel
  -> candidate successor vote
```

새 후보도

```text
current context literal subsequences
  x past exemplar literal subsequences
  -> fixed similarity kernel
  -> exemplar follower vote
```

다. persistent state는 labeled candidate ledger이고 Read는 literal similarity로 follower를
가중하는 같은 대수다. equality feature를 gapped subsequence feature로, candidate 두 글자를
긴 context로 바꾼 차이다.

## 기존 직접 반증

Boolean relation kernel의 incremental gain은 다음이었다.

```text
TRUE     +0.007581 BPC
SHUFFLE  +0.005718 BPC
TOKEN    +0.007399 BPC
TRUE 고유분 vs strongest control = +0.000182 BPC
```

적용률과 pair coverage는 높았지만 comparator가 거의 전부 소유했다. 이는 후보를 못 찾은
실패가 아니라 similarity-weighted follower가 GLIM 고유 관계를 추가하지 못한 실패다.

## kernel 자체의 추가 경계

1. top-K를 없애고 모든 exemplar를 합하면 `K_p`의 선형성 때문에 subsequence별
   feature-next count 합으로 factorize되어 gapped n-gram/co-occurrence table이 된다.
2. top-K를 유지하면 joint exemplar는 남지만 corpus 크기만큼 metric search 장부가 필요하다.
3. `p`, span, decay, context 길이를 키우는 것은 같은 kernel의 폭·차수 조정이다.
4. JMLR 양성은 supervised text classification이며 raw next-choice의 direct follower Read가 아니다.
5. 긴 GLIM bit열은 작은 alphabet의 흔한 subsequence가 대량 겹쳐 길이·빈도 지름길이 커진다.
6. 50M exact query는 exemplar 수에 선형이고, approximate retrieval을 붙이면 75차 posting이나
   별도 embedding/selector가 실제 Read를 소유한다.

## 근본·형식·공학 카드

```text
근본 구조:
  typed GLIM literal match는 실제로 쓰이며 provenance를 보존한다.

형식 계약:
  raw ledger union과 legal normalization은 가능하지만 작은 predictive Compose는 아니다.

공학 경로:
  feature 명시열거는 피하지만 exemplar search가 O(|D|)이고 small alphabet match가 조밀하다.

generic 부분:
  string subsequence kernel, kNN/kernel regression, follower vote.

GLIM 고유분:
  기존 같은 predictor 대수에서 +0.000182 BPC뿐이다.

미확인 주장:
  higher-order subsequence가 이 고유분을 두 자릿수 이상 키운다는 주장.
```

## 판정

```text
판정: BLOCKED_REPEAT__HIGHER_ORDER_LITERAL_KERNEL_REPAIRS_FAILED_RELATION_KERNEL
같은 실패 원인: similarity kernel의 관계이득을 controls가 거의 전부 소유.
실행하지 않은 것: 코드, 학습, GPU, p/span/decay 튜닝.
```

ordered subsequence DP는 유효한 계산도구지만 새 GLIM-P 상태 불변량은 아니다. 다음 탐색은
과거 exemplar와의 scalar similarity를 또 바꾸지 않고, 여러 과거 사실을 **새 관계로 합성한
결과**가 direct follower 복사 없이 legal prediction을 바꾸는 비동형 연산을 찾아야 한다.

`ACTIVE_SEARCH_CONTINUES`.
