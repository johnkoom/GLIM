# GLIM4-P 연속탐색 Cycle 205 — Fallback-Posterior Elimination

날짜: 2026-08-30  
후보명: `GLIM4-A/FPE`  
판정: `THEORY_PASS__READY_FOR_APPROVAL_ENGINEERING_ONLY`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = ENGINEERING_ONLY
PREDICTIVE_LAW_READY = NO
```

## 성공원인에서 도출

LCC의 실제 성공원인은 `count=1 row는 inference가 읽지 않는다`는 불변량을 이용해 확률오차 0으로
row를 삭제한 것이다. RPPER의 실제 성공원인은 서로 다른 count pair라도 exact KT posterior가 같으면
하나의 값으로 공유한 것이다.

FPE는 두 성공원인을 합친다.

```text
읽히는 long-context row라도
그 KT posterior가 실제 fallback posterior와 exact하게 같으면
주소와 값을 함께 삭제한다.
```

## GLIM 근본·형식·공학

- 근본: 문자→합법 초중종 실행비트 직접 치환을 그대로 사용한다.
- 형식: 64-bit literal history와 그 20-bit suffix는 GLIM bitstream의 실제 suffix 관계다.
- 공학: 삭제 뒤 miss는 기존 order20 Read를 실행하므로 decoder와 legal projection을 바꾸지 않는다.
- 경계: 고정어휘 full code의 전단사 한계와 장거리 의미관계 문제는 해결하지 않는다.

## exact 삭제식

long row count를 `(n0,n1)`, 같은 주소의 low20 fallback count를 `(m0,m1)`라 하자.

```text
p64 = (2*n1 + 1) / (2*(n0+n1) + 2)
p20 = (2*m1 + 1) / (2*(m0+m1) + 2)
```

다음 정수 등식이 성립할 때만 long row를 삭제한다.

```text
(2*n1 + 1) * (2*(m0+m1) + 2)
  ==
(2*m1 + 1) * (2*(n0+n1) + 2)
```

float epsilon, 빈도 threshold, validation 선택은 없다. overflow를 피하도록 기약분수 또는 wide integer로
검사한다. probability floor까지 포함한 기존 Read 함수와 bit-exact parity를 별도 확인한다.

## 왜 BPC가 정확히 같은가

기존 Read는 `64-bit row가 있고 total>=2`면 `p64`, 아니면 같은 rolling key의 low20에서 `p20`을 읽는다.
FPE가 삭제하는 row는 정의상 `p64=p20`이다. 따라서 모든 history에서 삭제 전후 next-bit probability가
같다. GLIM-C legal character probability는 같은 branch probability들의 곱과 정규화이므로 문자확률과
BPC도 같다.

mutable update 중에는 equality가 깨질 수 있으므로 FPE는 count merge가 끝난 frozen build에서만 실행한다.

## 과거 실패와 비동형

| 계열 | 삭제 기준 | FPE와 차이 |
|---|---|---|
| LCC count=1 | inference가 row를 읽지 않음 | FPE는 active row도 exact 동일출력이면 삭제 |
| GRB/pruning | 빈도·residual·validation threshold | FPE는 노브·오차·validation 0 |
| CTW/PPM | 여러 context 확률을 혼합 | FPE는 예측함수 자체 불변 |
| predictive quotient | successor future law까지 상태 병합 | FPE는 state 의미병합 없이 한 fallback과 출력만 동일 |
| RPPER | value symbol만 공유 | FPE는 redundant address 자체를 제거 |

따라서 실패한 threshold pruning이나 Cycle203의 posterior-state 병합을 다시 여는 것이 아니다.

## 여섯 메커니즘

```text
State:       FPE-reduced SDTL address + RPPER posterior + order20 fallback
Write:       exact 64/20-bit counts를 모두 합친 뒤 equality row 삭제
Compose:     shard count merge -> boundary replay -> FPE -> SDTL/RPPER rebuild
Read:        kept address는 p64, deleted/miss address는 exact-equal p20
Credit:      기존 KT next-bit likelihood; 새 학습 credit 없음
LegalOutput: 기존 canonical GLIM prefix-free projection 그대로
```

## 소유권과 한계

FPE 자체는 모든 bitstream에 적용 가능한 generic exact reduction이다. GLIM 고유 공학으로 승격하려면
같은 TRUE/SHUFFLE/TOKEN에서 TRUE의 redundant-row·byte 절감이 더 커야 한다. 그렇지 않아도 SDTL의
lossless backend 개선으로는 보존할 수 있지만 GLIM-P나 의미 알고리즘으로 부르지 않는다.

예측 BPC는 의도적으로 바뀌지 않는다. 따라서 Transformer 품질격차를 닫는 후보가 아니라, 사용자가 제안한
`GLIM bit 학습 + 큰 장부를 bit 구조로 효율화`의 다음 exact 단계다.

## 판정

```text
맞음:
  성공한 count=1 제거와 posterior 공유 원리에서 직접 도출된 새 exact 장부 가설이다.
  구현 전에 State/Write/Compose/Read/Credit/LegalOutput과 무손실 증명이 닫힌다.

틀림:
  FPE가 새 의미상태나 장거리 예측법칙이라는 주장.
  posterior가 같으므로 두 history의 미래상태도 같다는 주장.

미확인:
  100M에서 exact-equal row가 충분히 많아 78.16MB를 물질적으로 더 줄이는지.
  TRUE가 matched controls보다 더 큰 제거율을 갖는지.
```

다음 단계는 validation을 읽지 않는 100M 세 arm train-only oracle 한 번이다. 별도 승인 전에는 실행하지 않는다.
