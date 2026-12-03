# GLIM4-P 연속탐색 Cycle 240 — full-support 유량보존 장부 개선

작성일: 2026-08-30  
후보명: `GLIM4-A/U-FCEL` — Unpruned Flow-Conserved Exact Ledger  
판정: `NEW_FCEL_REFINEMENT__INACTIVE_SUPPORT_RESTORES_SPARSE_BOUNDARY__ACTUAL_TOTAL_AND_READ_NOT_MEASURED`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU_ORACLE = NOT_RUN
GPU = NOT_RUN
GLIM_P_READY_FOR_APPROVAL = NO
```

## Cycle235의 정확한 약점

기존 LCC/SDTL은 total count가 1인 order-64 context row를 삭제한다. 예측에는 쓰지 않는 row지만,
그래프에서도 삭제하면 live subgraph를 드나드는 모든 transition이 boundary imbalance가 된다. 따라서
Cycle235의 `tree flow = chord flow + boundary` 표현에서 boundary가 거의 row 수만큼 커질 수 있다.

핵심 수정은 **singleton row를 예측에서 활성화하지 않되, 유량보존 support에는 남기는 것**이다.

```text
prediction-active set: total(context) >= 2
flow-support set:      training stream에 한 번이라도 나타난 모든 context/edge
```

## exact 복원 정리

길이 `k=64`인 rolling context들을 vertex, 관측 next bit를 directed edge로 둔다. 각 training segment가
만드는 edge multiplicity를 `f`, incidence matrix를 `B`라 하면 full support에서는

```text
B f = b
```

이고 `b`는 각 segment의 시작·끝에만 존재한다. segment 수가 `D`면 nonzero boundary vertex는 최대 `2D`다.

support의 weak component마다 deterministic spanning tree를 하나 고르고 edge를 tree `T`와 chord `N`으로
나누면,

```text
B_T f_T = b - B_N f_N
```

이다. forest incidence의 component당 한 행을 제거한 행렬은 full rank이므로, chord multiplicity `f_N`과
boundary `b`가 주어지면 모든 tree-edge multiplicity `f_T`는 유일하게 복원된다. rooted tree postorder로
각 subtree의 residual imbalance를 합하면 `O(V+E)`에 계산된다.

자유도는 Cycle235와 같이

```text
mu = E - V + C
```

이며 직접 저장할 count 수는 모든 row가 아니라 `mu`개 chord와 corpus boundary다.

## 왜 pruned FCEL보다 강한가

```text
P-FCEL: 작은 live topology + 미지의 live/dead boundary 다수
U-FCEL: 큰 full topology + 최대 2D의 corpus boundary
```

둘 중 무엇이 작은지는 이론만으로 정할 수 없다. U-FCEL은 singleton topology 비용을 더 내는 대신
Cycle235의 가장 위험한 boundary value 장부를 제거한다. 두 exact codec의 실제 bit 수를 모두 계산한 뒤
1-bit mode header로 더 짧은 쪽을 고르는 것은 결과 튜닝이 아니라 정상적인 lossless model selection이다.

## 학습기와 장부 역할분리

```text
Learner / Write:
  raw GLIM bitstream의 rolling-64 transition을 drop 없이 외부 sort/aggregate한다.
  singleton도 support에는 남기고 prediction-active flag만 끈다.

Ledger / Freeze:
  full SDTL topology + deterministic forest + chord multiplicity + segment boundary를 저장한다.

Read mode A (load-reconstruct):
  load 때 tree count를 postorder로 전수 복원하고 active row만 KT posterior로 노출한다.
  기존 LCC prediction과 bit-exact 같아야 한다.

Read mode B (succinct direct):
  chord endpoint residual의 subtree sum으로 tree edge를 읽는다.
  SDTL colex ID와 forest subtree order의 저비용 mapping이 아직 미해결이므로 성능 주장을 금지한다.

LegalOutput:
  canonical GLIM prefix-free trie의 합법 terminal 정규화를 그대로 사용한다.
```

## 공학적 비용과 반례

- full support는 최대 training transition 수만큼 커진다. singleton이 거의 전부면 topology가 value 절감을 상쇄할 수 있다.
- `mu`가 작다는 보장은 없다. 반복과 branching cycle이 많으면 chord 수가 커진다.
- load-reconstruct는 artifact를 줄여도 runtime RAM에 tree count를 다시 만든다.
- succinct direct Read는 tree-order mapping/index를 합계에 넣기 전에는 해결된 것이 아니다.
- 이 유량법칙은 generic binary stream에도 성립한다. TRUE가 controls보다 짧다는 측정 없이는 GLIM 고유성이 아니다.

## 별도 승인 전 고정할 one-shot oracle

frozen 100M TRUE/SHUFFLE/TOKEN training artifact만 사용하고 validation은 읽지 않는다.

```text
1. full support V,E,C,mu,D와 singleton topology 수를 세 arm 모두 기록.
2. P-FCEL boundary와 U-FCEL corpus boundary를 실제 entropy-coded bits로 함께 계산.
3. U-FCEL에서 모든 edge multiplicity와 기존 active (n0,n1)를 전수 exact 복원.
4. mode header 포함 min(P-FCEL,U-FCEL) TRUE artifact <= 70,000,000 B.
5. load-reconstruct peak RSS <= 2 GiB, elapsed <= 20 min.
6. reconstructed active row 65,536개 KT posterior exact, p95 <= 8 us.
7. GLIM ownership은 TRUE normalized total bits/active-row가 best control보다 >=0.03 작을 때만 인정.
```

4~6 중 하나가 실패하면 forest·block·threshold를 바꿔 재시도하지 않는다. 1~6이 통과해도 BPC와
Transformer 비교는 기존 LCC와 동일하며, 7이 실패하면 generic bitstream ledger로만 남긴다.

## 근본·형식·공학 판정

```text
맞음:
  GLIM bitstream의 63/64 overlap은 독립 count row를 path-flow로 바꾼다.
  singleton을 inactive support로 남기면 corpus 내부 유량보존이 exact 복구된다.

틀림:
  예측에서 안 쓰는 singleton은 장부에서도 무조건 버리는 편이 작다.
  sparse boundary가 곧 sparse cycle 또는 작은 실제 artifact를 보장한다.
  이 개선이 새 의미학습법이나 Transformer 승리다.

미확인:
  늘어난 full topology보다 사라진 cut-boundary/count value가 실제로 더 큰가.
  78,156,364 B SDTL+RPPER보다 작고 빠른 exact 배포 장부가 되는가.
```

U-FCEL은 사용자가 말한 **글림비트 학습 Write + 글림비트 장부 Freeze** 결합을 더 정확히 만든
장부 후보이다. relation/semantic learner의 빈칸은 그대로이므로 GLIM-P 전체 후보로 승격하지 않는다.

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE235_FLOW_CONSERVED_LEDGER_CANDIDATE_2026-08-30.md`
- `GLIM4_A_SDTL_FINAL_ALGORITHM_SPEC_2026-08-30.md`
- `GLIM4_A_TCL_100M_TRAIN_ONLY_RESULT_20260830.json`
