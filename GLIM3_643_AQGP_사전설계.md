# GLIM3-643 AQGP 사전설계

## 질문

GLIM 종성 길이의 실제 출력 등가류를 **추론 구조가 아니라 학습 기하**로만 쓰면,
개별 음절의 표현 자유도를 잃지 않고 초기 표본효율을 높일 수 있는가?

## 알고리즘

출력 head의 원래 기울기를 `g`, GLIM 종성길이 그룹별 평균을 모든 행에 되돌린
직교 사영을 `P_G g`라 한다.

```text
g* = g + lambda(t) P_G g
g' = g* ||g|| / ||g*||
lambda(t) = lambda0 * cosine_decay(t), 이후 0
```

- `P_G^2=P_G`: 그룹 공통 방향만 가속한다.
- 그룹 내부 개별 방향 `g-P_Gg`는 삭제하지 않는다.
- 전체 head gradient norm은 원래와 같게 맞춘다.
- `lambda=0` 뒤에는 정확히 일반 AdamW다.
- 추론 그래프·파라미터·FLOP는 기준과 완전히 같다.

## 세 팔

- `BASE`: 원래 AdamW.
- `TRUE`: 실제 GLIM 종성길이 그룹 AQGP.
- `SHUFFLE`: 빈도대를 맞춰 GLIM frame을 행 순열한 그룹 AQGP.

TRUE와 SHUFFLE은 그룹 크기 multiset, 파라미터, 초기값, 배치, 데이터가 같다.

## 중복 경계

- 118의 token residual처럼 표현을 추가하지 않는다.
- 628~634 QOR처럼 logits에 잔차를 더하지 않는다.
- cache/slot/MoE/lookup/teacher가 없다.
- 일반 group auxiliary loss가 아니라 optimizer의 gradient subspace preconditioner다.

## 사망 게이트

H256 x 4, T256, raw GLIM58, joint softmax, 1M chars, 300 steps.

```text
BASE - TRUE >= +0.030 BPC
SHUFFLE - TRUE >= +0.015 BPC
```

둘 중 하나라도 실패하면 lambda·감쇠기간 튜닝 없이 643을 닫는다. 통과할 때만
1K 및 3시드로 간다. 외부 pretrained model·weight·embedding·teacher는 사용하지 않는다.
