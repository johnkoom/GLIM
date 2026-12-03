# GLIM4-P 연속 이론탐색 75차 — 표면검색 장부와 직접 follower 복사 환원

작성일: 2026-08-29  
상태: `SURFACE_RETRIEVAL_IS_POSITIVE__DIRECT_READ_STILL_REDUCES_TO_SUFFIX_OR_SELECTOR`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_75
```

## 활성 GOAL 카드

```text
활성 GOAL:
  문자-비트 직접치환과 legal execution을 지우지 않고 동적 문맥관계를 학습·선택 읽는
  GLIM 고유 일반 예측기관.

미해결 병목:
  큰 장부는 허용하되 dense hidden 없이 현재 문맥에 맞는 follower를 고르는 Read.

후보의 직접 메커니즘:
  현재 GLIM fragment 집합으로 corpus posting을 검색하고, 찾은 과거 문맥의 실제 follower를
  raw GLIM provenance 그대로 다음 legal branch에 투표시킨다.

직접 측정값:
  local LCC 고정 뒤 retrieval-only 증분 BPC, nonlocal retrieval mass,
  TRUE/SHUFFLE/TOKEN, |Theta|, |D|, query latency와 peak memory.

범위 이탈 방지:
  검색 응용이 아니라 다음 GLIM choice의 causal prediction만 다룬다.
```

## 새 외부 양성

`Surface-Based Retrieval Reduces Perplexity of Retrieval-Augmented Language Models`는 RETRO의
dense sentence-representation 검색을 BM25 표면검색으로 바꿨을 때 PPL이 `15.30 -> 12.55`로
내려갔다고 보고했다. token overlap은 dense distance보다 retrieval gain과 더 강하게
상관했고, 저자들은 RETRO 이득이 표면 중복에 크게 의존한다고 판정했다.

근거: https://aclanthology.org/2023.acl-short.45/

따라서 다음 원리는 맞다.

```text
큰 원문장부 + exact surface posting은 dense semantic embedding 없이도
예측에 유용한 과거 문맥 후보를 찾을 수 있다.
```

하지만 논문의 follower 통합기는 Transformer encoder와 chunk cross-attention이다. BM25가
후보를 찾았다는 사실만으로 비벡터 직접 Read가 완성된 것은 아니다.

## 종이 후보 — GLIM surface-ledger copy

```text
State:
  고정 controller Theta + GLIM block/posting/follower 장부 D.

Write(address,value):
  address = 직전 causal block의 canonical GLIM literal multiset,
  value = 바로 뒤 raw GLIM follower와 source position.

Compose(S_A,S_B):
  offset을 보정한 posting union + document frequency 합 + 경계 block 생성.

Read(query,state):
  현재 block의 literal posting 교집합/BM25로 top-K 과거 block을 찾고,
  그 follower의 다음 legal branch를 provenance와 함께 집계.

Credit:
  관측된 다음 branch를 새 follower row로 추가하고 prequential loss로
  retrieval-only mixture를 심판.

LegalOutput:
  follower vote를 GLIM-C legal branch 안에서 Dirichlet 정규화.
```

불변량은 learned semantic point가 아니라 `exact GLIM literal posting certificate -> raw follower`다.
학습 파라미터는 작게 유지할 수 있고, 관계정보는 장부 `D`에 정직하게 남는다.

## 코드 전 환원

### 1. exact terminal alignment

retrieved block 안에서 현재 끝 suffix와 같은 위치를 찾고 그 다음을 복사하면 global corpus
longest-suffix predictor의 부분집합이다. BM25는 검색공간을 줄일 뿐, 새로운 Read 법칙을 만들지
않는다. 이는 71차 Infini-gram/exact suffix 장부다.

### 2. bag overlap로 follower를 직접 투표

끝 정렬 없이 block overlap만으로 follower를 투표하면 order와 역할 binding을 버린 document
usage/Jaccard state다. 기존 330P document-usage bitset은 `97.7~98.0%` 발동했지만 주력 정확도
`36.7~41.0%`로 CCTC `48.7~50.7%`보다 낮았고, 합친 차이 CI도 `[-15.89,-5.78]pp`였다.

### 3. gapped/edit alignment

순서와 일부 불일치를 보존하려고 edit/subsequence alignment를 쓰면 실제 selector는 alignment
cost다. 고정 equality cost는 surface analogical/suffix 계열이고, 의미에 맞춘 learned cost는
dense metric 대신 거리 table/program을 둔 것이다. exact alignment path ensemble을 보존하면
proof-DAG/parse-forest 장부, top-1/K로 자르면 어떤 path를 남길지 원래 selector 문제가 남는다.

### 4. Transformer 없는 통합의 증거 공백

외부 양성의 PPL은 BM25 단독 follower vote가 아니라 Transformer cross-attention이 retrieved
chunk를 통합한 결과다. 이를 그대로 GLIM 양성으로 계산할 수 없다.

## GLIM 고유분 감사

- full-character overlap은 일대일 TOKEN에서도 동일하다.
- canonical partial fragment posting만 TRUE 고유분이 될 수 있다.
- 기존 fragment co-occurrence graph의 TRUE-control 고유분은
  SHUFFLE `+0.009771`, TOKEN `+0.012238 BPC`로 `0.03` 사전관문 미달이다.
- 100M의 강한 `+0.085/+0.107 BPC`는 short raw-bit context에 있었고 far-bit 효과는 0을 걸쳤다.

표면검색은 큰 장부·작은 파라미터 방향의 강한 양성이나, 현재 증거에서는 GLIM 고유 비국소
Read로 확대되지 않는다.

## 근본·형식·공학 카드

```text
근본 구조:
  canonical literal path가 posting key와 legal output까지 남는다.

형식 계약:
  provenance, additive compose, probability mass 1은 닫을 수 있다.

공학 경로:
  작은 Theta는 가능하지만 D=Omega(corpus)이며 exact BM25/align query 비용이 크다.

generic 부분:
  inverted index, BM25, kNN follower voting, edit alignment.

GLIM 고유분:
  partial program overlap뿐이며 현재 자연 고유신호는 약 +0.01 BPC.

미확인 주장:
  direct follower vote가 Transformer 통합 없이 큰 PPL 이득을 유지한다는 주장.
```

## 판정

```text
판정: NO_NEW_HYPOTHESIS_IN_CYCLE_75
환원: exact copy -> Infini-gram; bag vote -> document-usage ledger;
      loose alignment -> distance/path selector.
실행하지 않은 것: 코드, 학습, GPU.
```

남는 새 필요조건은 단순 retrieval recall이 아니다. retrieved raw follower들을 현재 문맥의
관계에 맞게 **embedding·parser·edit metric 없이** 구별하고, 그 direct Read만으로 exact suffix
대비 nonlocal `>=0.05 BPC`, TRUE-control 각각 `>=0.03 BPC`가 될 구조적 근거가 필요하다.

`ACTIVE_SEARCH_CONTINUES`.
