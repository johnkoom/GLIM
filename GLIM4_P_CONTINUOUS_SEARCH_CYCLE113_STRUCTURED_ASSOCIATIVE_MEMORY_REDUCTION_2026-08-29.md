# GLIM4-P 연속탐색 Cycle 113 — 구조중복 연상기억 환원

작성일: 2026-08-29  
판정: `BLOCKED_VECTOR_CONSTRAINT_MEMORY__NO_NATURAL_NONLOCAL_GROUNDING`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 조사 질문

`relation entropy`보다 작은 상태로 선택기억을 보존할 수 있다는 직접 선례가 있는가.

## 찾은 양성

Karbasi·Salavati·Shokrollahi의 연상기억은 입력 패턴들이 낮은 차원의 국소 부분공간에 있다는
강한 중복을 이용해 네트워크 크기에 대해 지수적인 패턴 수를 복원한다. 독립 패턴을 공짜로
저장한 것이 아니라, 허용 패턴 집합을 규정하는 희소 선형 제약을 저장한 것이다.

근거:

- https://proceedings.mlr.press/v28/karbasi13.html
- https://proceedings.mlr.press/v28/karbasi13.pdf

## 실행계약 환원

```text
State       = overlapping patch별 sparse dual vector / weight matrix W(i)
Write       = 입력 patch와 W(i)의 내적오차를 줄이는 반복 gradient update
Compose     = 겹치는 patch들의 constraint/error-correction 합의
Read        = noisy full pattern을 제약집합 안의 pattern으로 복원
Credit      = W(i)x(i)=0 위반과 sparsity penalty
LegalOutput = 별도의 GLIM 합법 decoder를 붙일 수는 있음
```

## 탈락 이유

1. 상태 자체가 실수 dual vector와 weight matrix다. 무벡터 조건을 탈출하지 못한다.
2. query는 저장 패턴의 noisy full/partial copy다. 임의 관계에 대한 selective inverse query가 아니다.
3. 지수 용량은 입력이 국소 저차원 부분공간이라는 가정에서 나온다. 독립 arbitrary relation의
   정보량보다 작은 보편 물리상태 정리가 아니다.
4. 논문 실험은 synthetic structured pattern이다. 자연어 nonlocal 의미관계가 같은 제약을 가진다는
   직접 자료가 없다.
5. GLIM의 확인된 중복은 합법 음절조립·형태교대·OOV 공유다. 이를 patch constraint로 만들면
   GLIM-C에는 유효하지만 일반 GLIM-P 주소가 생기지 않는다.
6. 같은 문자/토큰열과 같은 제약을 TOKEN 기준선도 상수 크기 전처리 뒤 학습할 수 있다.

## 판정

`중복이 있으면 장부보다 작은 법칙으로 기억한다`는 원리는 맞다. 그러나 현재 확보된 구현은
벡터 제약행렬이고, 절약분은 이미 확인된 국소 중복에 한정된다. Cycle 112의 세 번째 관문을
통과하지 않는다.

