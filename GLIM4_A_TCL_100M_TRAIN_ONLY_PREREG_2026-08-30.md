# GLIM4-A/TCL 100M train-only 사전등록

작성일: 2026-08-30  
상태: `PREREGISTERED__AUTONOMOUS_TRAIN_ONLY_AUDIT`

## 목표 잠금

사용자가 허용한 `큰 비트장부 + 작은 GLIM 실행기` A 경로 안에서, LCC의 예측확률을
근사하거나 학습기를 접붙이지 않고 **count 장부의 전이 중복만 정확 제거**한다.

이 감사는 새 의미기관·Transformer 승리·장거리 일반화를 주장하지 않는다. TRUE/SHUFFLE/TOKEN
100M 봉인 checkpoint의 train state만 읽으며 validation, 새 학습, GPU를 쓰지 않는다.

## 성공원인과 실패경계

- LCC 성공원인: 조회되지 않는 count=1 row를 exact 삭제해 확률오차 0으로 줄였다.
- 새 관찰: raw order64 key의 다음 상태는 `succ(k,b)=(k<<1)|b`로 고정된다. 따라서 live key
  집합은 각 row의 다음-bit count와 독립이 아니며, successor membership이 count pair의 일부를
  이미 설명할 수 있다.
- Boundary-Aligned Forest/LCC fusion, GRB, LPCO처럼 값을 작은 정적 규칙으로 **예측**하지 않는다.
- Infini-gram/FM-index처럼 원 corpus나 무제한 suffix index로 바꾸지 않는다.
- exact key-set 정보하한은 그대로 인정한다. key 압축·Transformer-size 주장은 금지한다.

## 고정 알고리즘

각 정렬 key `k`에 대해 live set `S`에서 `succ(k,0)`, `succ(k,1)` membership을 계산한다.

1. 두 successor 중 정확히 하나만 live면 그것을 기본 next bit로 둔다.
2. 실제 반대 bit count가 0이면 exception flag 0과 total count만 저장한다.
3. 반대 bit count가 양수면 exception flag 1과 exact `(zero,one)`을 저장한다.
4. successor가 둘 다 live거나 둘 다 없으면 exact `(zero,one)`을 저장한다.
5. unique-successor exception flag는 bit-pack한다. count는 unsigned LEB128로 쓴다.
6. 정렬 row 65,536개마다 payload를 zlib level 9로 독립 압축하고 uint64 block offset을 둔다.

동일한 block/zlib 조건에서 topology를 쓰지 않고 모든 `(zero,one)`을 LEB128로 저장한
`VARINT_BASE`를 matched storage control로 둔다.

## 여섯 메커니즘

```text
State:
  기존 sorted uint64 live keys + TCL block value stream + order20 table + code metadata.

Write(address,value):
  학습 중에는 기존 LCC와 동일하게 raw GLIM order64 address의 zero/one count를 증가.

Compose(S_A,S_B):
  기존 count table을 exact 합산하고 최대 63-bit 경계사건을 재생한 뒤 TCL로 다시 봉인.

Read(query,state):
  key를 찾고 successor membership을 계산한 뒤 해당 block을 풀어 exact count pair를 복원.

Credit:
  LCC와 동일한 local next-bit count likelihood. 새 teacher/gradient 없음.

LegalOutput:
  복원한 동일 count로 canonical prefix-free GLIM terminal mass를 그대로 정규화.
```

## 고정 입력

- `GLIM4_LCC_TRUE_100M_PACKED_20260826.npz`
- `GLIM4_LCC_SHUFFLE_100M_PACKED_20260826.npz`
- `GLIM4_LCC_TOKEN_100M_PACKED_20260826.npz`
- block rows `65,536`
- zlib level `9`
- arms, row order, count, key, threshold는 변경하지 않는다.

## Gate

공학 승격은 모두 만족해야 한다.

1. 세 arm 모든 block의 decoded zero/one이 원본과 bit-exact.
2. 세 arm TCL value bytes가 현재 fixed value bytes의 `<=0.60x`.
3. 세 arm 총 resident bytes가 현재의 `<=0.87x`.
4. 세 arm 모두 matched `VARINT_BASE`보다 topology gain `>=0.10 bit/row`.
5. artifact SHA, sorted uniqueness, overflow 복원이 모두 통과.

GLIM 고유 승격은 추가로 다음을 만족해야 한다.

6. TRUE topology gain이 SHUFFLE과 TOKEN의 큰 값보다 `>=0.03 bit/row` 높다.

6번만 실패하면 generic exact storage compiler로만 보존하며 GLIM 고유 알고리즘으로 부르지 않는다.
1~5 중 하나라도 실패하면 TCL을 폐기하고 block 크기, compressor, varint, threshold를 조정하지 않는다.

## 산출물

- `GLIM4_A_TCL_100M_TRAIN_ONLY_AUDIT.py`
- `GLIM4_A_TCL_100M_TRAIN_ONLY_RESULT_20260830.json`
- `GLIM4_A_TCL_100M_TRAIN_ONLY_VERDICT_2026-08-30.md`

