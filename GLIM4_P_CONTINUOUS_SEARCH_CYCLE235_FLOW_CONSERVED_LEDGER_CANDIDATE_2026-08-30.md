# GLIM4-P 연속탐색 Cycle 235 — 경로유량 보존 장부 후보

작성일: 2026-08-30  
후보명: `GLIM4-A/FCEL` — Flow-Conserved Exact Ledger  
판정: `NEW_EXACT_STORAGE_CANDIDATE__NEEDS_LIVE_BOUNDARY_AND_RANDOM_READ_ORACLE`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
VALIDATION = NOT_READ
CPU_ORACLE = NOT_RUN
GPU = NOT_RUN
GLIM_P_READY_FOR_APPROVAL = NO
```

## 성공 원인에서 출발

SDTL/RPPER는 100M TRUE의 `41,313,682`개 order-64 row를 exact 보존하면서
`504,175,185 B -> 78,156,364 B`, end-to-end p95 `6.533 us`를 달성했다. TCL은
`succ(k,b)=(k<<1)|b`의 successor membership만으로 value를 더 줄일 수 있음을 보였지만
TRUE 고유성은 없었다.

FCEL은 아직 쓰지 않은 더 강한 exact 불변량을 사용한다. 하나의 bitstream이 만드는 order-64
count는 de Bruijn graph 위 directed path의 edge multiplicity다. 따라서 내부 node `v`에서

```text
sum_e_in(v) count(e) - sum_e_out(v) count(e) = boundary(v)
```

가 정확히 성립한다. 시작·끝과 live/dead 절단을 제외하면 boundary는 0이다. 문헌의 weighted
de Bruijn graph에서도 이를 multiplicity flow conservation으로 사용한다.

1차 근거:

- https://pmc.ncbi.nlm.nih.gov/articles/PMC7491180/
- https://pmc.ncbi.nlm.nih.gov/articles/PMC8066325/

## 자유도 경계

관측 directed support graph가 `V`개 node, `E`개 positive edge, `C`개 weak component이면 incidence
matrix rank는 `V-C`이고, boundary vector가 주어졌을 때 count flow 자유도는

```text
mu = E - V + C
```

다. 즉 deterministic spanning forest의 tree-edge count는 non-tree edge count와 boundary에서
복원할 수 있다.

현재 TRUE 실제값에서 pure row는 `34,981,371`, branching row는 `6,332,311`이다. 모든 successor가
보존된 단일 연결 그래프라는 낙관경계에서는

```text
E = pure + 2*branch = 47,645,993
mu = E - V + 1 = 6,332,312
```

로, 4,131만 posterior row 대신 약 633만 cycle 자유도만 직접 저장하면 된다. 이는 아직 측정값이
아니다. 현재 배포 장부는 total=1 row를 삭제했으므로 live/dead 절단 boundary가 얼마나 드문지와
그 entropy를 반드시 포함해야 한다.

## 후보 장부

```text
State:
  SDTL support topology
  + deterministic spanning forest
  + non-tree edge multiplicities
  + sparse live/dead boundary imbalance
  + reconstruction checkpoints
  + order20 fallback + GLIM-C state.

Write(address,value):
  mutable 학습 중에는 기존 exact edge count를 갱신한다.
  freeze 시 support graph와 incidence law로 chord/boundary representation을 만든다.

Compose(S_A,S_B):
  두 chunk의 edge multiplicity를 합하고 최대 64-bit 경계 사건을 재생한 뒤
  같은 deterministic forest로 다시 factor한다. prediction count는 exact 보존된다.

Read(query,state):
  query history의 두 outgoing edge count를 chord/boundary checkpoint에서 복원한다.
  KT posterior와 GLIM-C projection은 기존 LCC와 bit-exact 동일해야 한다.

Credit:
  BPC는 바꾸지 않는다. value artifact bits + checkpoint bits + boundary bits + p95를 최소화한다.

LegalOutput:
  기존 canonical GLIM prefix-free trie의 합법 terminal 정규화를 그대로 사용한다.
```

## 한 번짜리 기존-artifact oracle gate

새 학습이나 validation 열람 없이 TRUE/SHUFFLE/TOKEN 100M frozen count만 사용한다.

```text
1. 세 arm 모든 row의 (n0,n1) 전수 exact reconstruction.
2. boundary vector, E,V,C,mu와 실제 entropy를 숨김없이 기록.
3. TRUE value artifact <= 30,000,000 B.
4. SDTL address와 합친 total <= 70,000,000 B.
5. load/reconstruct peak RSS <= 6 GiB, elapsed <= 20 min.
6. random 65,536 live/absent query p95 <= 15 us가 가능한 checkpoint 상한을 제시.
7. GLIM 고유 주장에는 TRUE normalized bits/row가 best SHUFFLE/TOKEN보다 >=0.03만 허용.
```

3·4 또는 boundary sparsity가 실패하면 forest·block·varint를 튜닝하지 않고 닫는다. 1~5가 통과해도
6의 실제 codec 전에는 배포 PASS가 아니다.

## 근본·형식·공학 판정

```text
맞음:
  order-64 count는 독립 row가 아니라 exact path-flow다.
  cycle 자유도 + boundary 장부로 exact value storage를 더 줄일 가능성이 있다.

틀림:
  633만 수치가 현재 pruned live graph에서 이미 확인됐다.
  flow 보존이 BPC·의미·장거리 relation을 개선한다.
  generic binary path law가 자동으로 GLIM 고유법칙이다.

미확인:
  live/dead boundary와 random Read index까지 포함하고도 78.16MB를 유의하게 줄이는가.
```

FCEL은 사용자 제안 중 **장부 알고리즘**의 새 후보다. GLIM-P의 route/semantic learner는 아니므로
전체 GOAL 후보로 승격하지 않는다. 코드 작성·CPU oracle은 별도 명시 승인 전 열지 않는다.
