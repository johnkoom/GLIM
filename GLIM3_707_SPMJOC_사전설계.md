# GLIM3-707 SPMJOC 사전설계

이름: **Symmetric Permutation-Marginalized Joint Open Composer**.

## 발명

656의 `C→J→T` 한 순서는 generic unseen에는 강했지만 희귀 초성군에서 첫 조건확률이
무너졌다. 707은 결과를 보고 순서를 고르지 않고 초·중·종의 여섯 chain-rule 순서를
처음부터 모두 학습해 정확한 확률 혼합으로 만든다.

```text
p_open(y|h) = (1/6) sum_{pi in S3}
  p(r_pi1|h) p(r_pi2|h,r_pi1) p(r_pi3|h,r_pi1,r_pi2)
```

각 chain과 혼합은 19×21×28 전체에서 정확히 정규화된다. 관측 음절은 자유 dense
joint head가 맡고, unseen support만 composer가 맡는다. 둘은 calibration split의 실제
발생률 `rho`로 다음처럼 확률공간에서 결합한다.

```text
p(y) = (1-rho) p_dense(y),  y in seen
p(y) = rho p_open(y),       y in active unseen support
```

따라서 beta로 서로 다른 score geometry를 접합한 652~656과 달리 전체 확률합이 항상
1이다. train loss는 dense CE + `0.25 * (-log p_open(target))`; 추론에서 seen row는
dense 자유도를 그대로 가진다.

## 새 final 계약

647~672에서 쓴 모든 OOV 문자를 전부 제외한다. 남은 문자에서 validation loss를 보지
않고 train count만으로 다음을 고른다.

- challenge initial: 후보 27개 이상인 초성 중 총 train mass가 가장 작은 초성.
- generic: 나머지 초성에서 균형 선발한 81자.
- 각 집합을 `cal/dev/final`로 9 challenge + 27 generic씩 분할한다.

cal은 `rho`만 정하고, dev가 다음을 못 넘으면 final은 열지 않는다.

```text
combined TRUE-TOKEN/SHUFFLE >= 0.25
combined TRUE-ORDERED >= 0.10
generic/challenge에서 TRUE-control 방향 모두 양수
```

final 등록문:

```text
mass-matched uniform - TRUE >= 0.50 BPC
TRUE-TOKEN >= 0.50, TRUE-SHUFFLE >= 0.50, CI95 low > 0
TRUE-ORDERED >= 0.25, CI95 low > 0
generic/challenge 각각 TRUE-TOKEN/SHUFFLE >= 0.25, CI95 low > 0
known joint BPC가 최선 control보다 0.05 이상 나쁘지 않음
```

`ORDERED/TRUE/TOKEN/SHUFFLE`는 같은 여섯 chain과 dense body를 전부 가져 parameter와
초기값이 같다. ORDERED만 학습·평가에서 첫 chain을 사용한다. TRUE/TOKEN/SHUFFLE는
각각 canonical, unique random triple, 빈도대 tuple shuffle을 쓴다.

통과 때만 같은 split으로 40M/1200-step 3시드에 간다. 실패하면 chain 가중치, 순서,
aux weight, support mass를 튜닝하지 않는다. 외부 pretrained model, weight, embedding,
teacher는 사용하지 않는다.
