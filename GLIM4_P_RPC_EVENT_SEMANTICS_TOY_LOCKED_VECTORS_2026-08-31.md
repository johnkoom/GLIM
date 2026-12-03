# GLIM4-P/RPC RESET/OOV relation toy 고정 정답표

날짜: 2026-08-31  
상태: `LOCKED_BEFORE_CODE__RESET_OOV_SEPARATION`

## 고정 symbol

```text
A = 0
B = 1
C = 2
OOV = -1
RESET = -2
DISTANCES = (1,2)
```

OOV는 lexical slot을 한 칸 소비하지만 edge endpoint가 아니다. RESET만 relation run을 끊는다.

## 직접 summary 정답

```text
[A, OOV, B]
  d1 edges = {}
  d2 edges = {(A,B):1}

[A, RESET, B]
  d1 edges = {}
  d2 edges = {}

[A, OOV, B, C]
  d1 edges = {(B,C):1}
  d2 edges = {(A,B):1}

[A, B, OOV, C]
  d1 edges = {(A,B):1}
  d2 edges = {(B,C):1}
```

## Compose 정답

각 direct summary와 아래 segmented Compose가 전수 동일해야 한다.

```text
[A] ++ [OOV,B]
  => d2 {(A,B):1}

[A,OOV] ++ [B,C]
  => d1 {(B,C):1}, d2 {(A,B):1}

[A,RESET] ++ [B]
  => no cross-seam edge

[A,B] ++ [OOV] ++ [C]
  => d1 {(A,B):1}, d2 {(B,C):1}
```

summary의 open head/tail은 RESET 전후를 넘지 않으며, OOV를 제거하지 않고 마지막/처음 두 lexical slot에
포함해야 한다.

## 고정 gate

```text
direct expected edge dictionaries exact
2/3 segment Compose exact
OOV sequence와 RESET sequence의 digest inequality
[A,OOV,B] d2 count == 1
[A,RESET,B] d2 count == 0
edge source/target are always >=0
```

OOV를 배열에서 삭제하면 `[A,OOV,B]`가 잘못된 d1 `A->B`를 만든다. OOV를 RESET으로 바꾸면 올바른 d2를
잃는다. 두 구현 모두 반드시 실패해야 한다.
