# GLIM4-P 연속탐색 Cycle 150 — 고정 compiler 자원분리 조건 정정

작성일: 2026-08-30  
판정: `CORRECTION__RELATION_COUNT_TOKEN_OVERHEAD_CLAIM_RETRACTED__CANONICAL_LAW_GATE_ONLY`

## 이전 턴 진전 판정

Cycle148~149는 HBR-KT의 offline FORM 장식과 token-class Read를 적발해 READY를 철회했으므로 진전이다.
다만 Cycle149의 다음 조건 중 `TOKEN compile에는 관계 수 비례 추가 상태가 필요하다`는 문장은 Cycle56/116
고정 알파벳 모사정리와 충돌했다. 이번 cycle에서 그 조건을 철회한다.

## 정확한 모사정리

한글 알파벳 `Sigma`, canonical compiler `phi`, 최대 code 길이 `L`이 고정이라고 하자. GLIM 알고리즘
`A=(M,U,R)`가 매 literal을 online으로 읽고 어떤 동적 의미상태 `M`을 갱신해도, token 알고리즘 `B`는
각 `x`에서 `phi(x)`를 생성한 뒤 같은 `U`와 `R`을 실행한다.

```text
B(x_t):
  for literal in phi(x_t):
    M = U(M, literal)
  return R(M)

time_B <= L * time_U + constant compiler
space_B = space_A + O(1)
```

따라서 literal이 runtime Write/Read에 남는다는 사실은 active GOAL의 lineage 조건에는 필요하지만,
TOKEN 대비 계산계급·관계상태 크기 분리를 증명하지는 않는다. TOKEN이 canonical compiler를 명시적으로
받으면 그것은 다른 알고리즘이 아니라 같은 GLIM 알고리즘의 입력 wrapper다.

## HBR-KT 폐쇄가 유지되는 이유

HBR-KT는 위 simulator보다 더 약하다. 배포 시 compiler나 literal transition조차 실행하지 않고 `z_W`,
word degree, context count, trie만 읽는다. 그러므로 Cycle148의 `GLIM FORM은 offline regularizer` 판정과
READY 철회는 그대로 유효하다.

## 남는 세 소유권

```text
1. limited learner bias:
   compiler를 모르는 matched TOKEN/SHUFFLE보다 canonical proper-part가
   같은 parameter·표본·MDL에서 natural law를 더 빨리/짧게 학습한다.

2. open world:
   고정 table에 없는 새 합법 음절·부분조립을 즉시 실행한다.

3. engineering/compiler:
   forced path, legal output, 직접 bit hardware가 실제 저장·지연·전력을 줄인다.
```

2는 기존 OOV relation mass에서 일반 GLIM-P 문턱에 못 미쳤고, 3은 GLIM-C 성과다. 따라서 현재 GOAL의
유일한 열린 GLIM-P 소유권은 1이다.

## 교정된 다음 관문

```text
자연 nonlocal relation family R와 canonical proper-part program C_true가 있어

mass(R) >= 5%
incremental TRUE-local >= 0.05 BPC
TRUE-SHUFFLE >= 0.03 BPC
TRUE-TOKEN   >= 0.03 BPC
MDL(C_true + residual) < MDL(C_control + residual)

을 같은 learner class, search budget, parameter bits, data order에서 만족해야 한다.
```

unrestricted TOKEN+`phi` simulator는 이 대조의 control이 아니라 동일 알고리즘 검산팔이다. 반대로 TOKEN에
compiler를 주지 않는 matched 대조는 GLIM의 유한표본 inductive bias만 측정한다.

## 실행 판정

```text
NEW_READY_CANDIDATE = NONE
CODE = NOT_WRITTEN
CPU_RUN = NOT_RUN
GPU_RUN = NOT_RUN
NEXT = NATURAL_CANONICAL_LAW_EVIDENCE_ONLY
```

이 정정은 목표를 낮추지 않는다. 거짓 비모사 조건을 제거하고 실제로 반증 가능한 GLIM 고유분만 남긴다.
