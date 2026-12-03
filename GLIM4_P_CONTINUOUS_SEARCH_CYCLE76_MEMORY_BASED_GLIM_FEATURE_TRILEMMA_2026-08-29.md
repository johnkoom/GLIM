# GLIM4-P 연속 이론탐색 76차 — 기억기반 GLIM feature 삼분기

작성일: 2026-08-29  
상태: `EXEMPLAR_MEMORY_FITS_SMALL_THETA__RAW_FEATURE_BIRTH_REMAINS_UNSOLVED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_76
```

## 활성 GOAL 카드

```text
활성 GOAL:
  GLIM literal을 지우지 않고 동적 문맥관계를 학습·보존·선택 읽는 일반 예측기관.

미해결 병목:
  큰 exemplar 장부에서 현재 문맥과 예측관계가 같은 사례를 고르는 비벡터 query.

후보 메커니즘:
  모든 causal GLIM 사례를 그대로 저장하고, symbolic feature의 정보이득 가중 overlap으로
  이웃을 골라 다음 legal branch 분포를 읽는다.

직접 측정값:
  local LCC 고정 뒤 kNN-only 증분 BPC, far feature 사용량, TRUE/SHUFFLE/TOKEN,
  |Theta|, |D|, query throughput와 peak memory.

우회 방지:
  PP attachment/POS 같은 응용분류가 아니라 raw next-choice만 목표로 한다.
```

## 외부 성공원리

Zavrel과 Daelemans의 Memory-Based Learning은 사례를 추상 규칙으로 압축하지 않고 전부
저장한 뒤 symbolic feature overlap과 information-gain 가중치로 이웃을 선택했다. 논문은
feature `F`개의 가중치만으로 최대 `2^F` backoff schema의 우선순위를 암묵적으로 정할 수
있고, PP attachment와 POS tagging에서 당시 최고 수준 결과를 보고했다.

근거: https://aclanthology.org/P97-1056/

이는 다음을 직접 지지한다.

```text
큰 사례장부 D + 작은 relevance controller Theta
-> 많은 예외를 보존하면서 학습 파라미터를 작게 유지할 수 있다.
```

반대로 2025 kNN-LM 감사는 retrieval이 기억집약 과제에는 강하지만 여러 정보를 합성해야 하는
추론에는 약했고, perfect retrieval oracle에서도 정답 통합에 실패했다고 보고했다.

근거: https://aclanthology.org/2025.naacl-short.40/

따라서 `사례 검색`과 `관계 합성`은 같은 능력이 아니다.

## 종이 후보 — GLIM exemplar backoff memory

```text
State:
  causal GLIM context feature 사례와 다음 branch label의 append-only 장부 D,
  feature별 train-only information gain w_f.

Write(address,value):
  address = 현재 GLIM literal feature pattern,
  value = 실제 다음 legal branch와 source position.

Compose(S_A,S_B):
  사례 union + feature/class count 합산; w_f는 합친 count에서 재계산.

Read(query,state):
  d(q,x)=sum_f w_f [q_f != x_f]의 최소거리 사례들에서 branch 상대빈도 집계.

Credit:
  관측 label을 사례와 feature/class count에 추가해 이후 거리 우선순위를 바꿈.

LegalOutput:
  두 legal branch의 neighbor count를 KT/Dirichlet로 정규화.
```

learned symbol embedding은 없고 모든 일치·불일치는 GLIM literal provenance를 유지한다.
관계정보는 파라미터가 아니라 사례장부에 남는다.

## raw GLIM feature의 삼분기

### A. 고정 위치·고정 lag bit

직전/로그간격 GLIM choice bit를 `F`개 고르면 계산은 가능하다. 그러나 relevance `w_f`는
문맥에 따라 달라지지 않는 전역 scalar다. 같은 위치의 먼 bit가 어떤 객체·역할인지 구별하지
못하며, Selective FAR Router와 raw far-bit 감사에서 TRUE far 고유효과는 0을 걸쳤다.

이는 `fixed positional Hamming exemplar`로서 새로운 address birth가 아니다.

### B. 위치 없는 fragment multiset

모든 GLIM substring/part를 feature로 두면 현재 query가 surface posting을 직접 만든다. 하지만
순서와 occurrence binding을 잃어 75차 BM25/document-usage vote로 환원된다. order n-gram을
추가할수록 exact suffix/context ledger가 된다.

### C. label로 feature conjunction을 학습

상호작용 feature를 자동 생성하면 relation을 표현할 수 있지만, 후보공간은 `2^F`이고 살아남은
conjunction을 저장하는 state는 concept lattice, Tsetlin/Boolean clause, version space,
decision-tree/program ledger 중 하나다. 작은 `F` weight라는 MBL의 장점도 사라진다.

## 합성 반례

`A`와 `B`에서 각각 가장 가까운 이웃이 같아도 `A++B`의 feature pattern은 새 conjunction을
만들 수 있다. 사례 union은 associative하지만 예측관계의 composition은 아니다.

```text
S(A ++ B) = Compose(S(A),S(B))
```

를 raw history 재열람 없이 보장하려면 모든 cross-boundary feature를 추가해야 하며, 이는
context-growing ledger다. 장부 자체는 허용되지만 query당 비교와 저장량이 `O(NF)` 또는
index 크기로 이동한다.

## GLIM 고유분

- canonical partial literal이 유사 사례를 더 잘 모으면 TRUE 고유 이득이 가능하다.
- 그러나 기존 far-bit, relation-law, fragment-graph의 canonical 고유분은 최대 약 `0.012 BPC`다.
- MBL의 양성 과제는 사람이 정한 POS·lexical·attachment feature를 사용했으며 raw 문자비트에서
  feature를 자생시킨 결과가 아니다.

따라서 외부 성공원리를 그대로 GLIM 의미 query 성공으로 옮길 수 없다.

## 근본·형식·공학 카드

```text
근본 구조:
  literal match와 legal output에서 GLIM path가 유지된다.

형식 계약:
  append/union과 branch normalization은 닫히지만 관계 Compose는 사례 재검색에 의존한다.

공학 경로:
  Theta=O(F)는 작지만 D=O(NF), naive Read=O(NF); index는 별도 장부비용이다.

generic 부분:
  kNN, information gain, Hamming/overlap metric, exemplar voting.

GLIM 고유분:
  canonical partial match뿐이며 비국소 자연 ownership은 문턱 미달.

미확인 주장:
  raw GLIM만으로 작은 F가 semantic relation을 충분히 구별한다는 주장.
```

## 판정

```text
판정: NO_NEW_HYPOTHESIS_IN_CYCLE_76
실패 필요조건: self-born nonlocal feature/address와 relation composition.
실행하지 않은 것: 코드, 학습, GPU.
```

기억기반 학습은 `큰 장부 + 작은 파라미터`가 실제 가능한 성공계열이라는 점을 강화한다. 그러나
그 성공은 좋은 feature가 주어진 경우다. 다음 후보는 raw GLIM에서 **사람이 정한 feature 없이**
현재 outcome에 관련된 비국소 correspondence를 만들면서, feature 수나 query 비용을 모든
conjunction으로 폭발시키지 않아야 한다.

`ACTIVE_SEARCH_CONTINUES`.
