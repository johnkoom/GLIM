# GLIM4-P 연속 이론탐색 58차 — left-inverse binding 정보하한

작성일: 2026-08-29  
상태: `LEFT_INVERSE_REQUIRES_INJECTIVE_MEMORY__NATURAL_ENTROPY_ESCAPE_ONLY`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_58
```

## 묻는 것

57차 뒤 남은 형식은 한 상태가 `Write(address,value)`를 수행하고 같은 상태에 대한
`Read(query,state)`가 그 결합을 역으로 꺼내는 경우다. key/value 배열을 합치거나 write와
read를 같은 연산의 정·역방향으로 만들어도 10차 기억하한을 피할 수 있는지 판정한다.

## 정리 1 — exact left inverse는 쓰기상태를 injective하게 만든다

주소가 `n`개이고 각 값이 `r`개 중 하나인 relation map을 `V=(V_1,...,V_n)`라 하자.
모든 map과 모든 주소 `i`에 대해

```text
Read(i, Write(V)) = V_i
```

이면 `Write`는 injective다. 서로 다른 `V`와 `V'`가 같은 상태로 쓰였다고 가정하면 둘이
다른 주소 `j`가 존재한다. 그러나 같은 상태에 대한 `Read(j,·)`는 한 값만 낼 수 있어
`V_j`와 `V'_j`를 동시에 맞힐 수 없다. 모순이다.

따라서 가능한 상태가 최소 `r^n`개이고 물리 상태가 `M` bit라면

```text
M >= log2(r^n) = n log2(r).
```

write/read가 adjoint, involution, reversible transition 또는 동일 회로의 양방향 실행이어도
left inverse가 존재한다는 사실 자체가 이 하한을 만든다.

## 정리 2 — 근사 query도 선형 정보량을 요구한다

각 `V_i`가 독립인 uniform `r`-ary 값이고 모든 주소의 복원오류가 `<= epsilon`이라 하자.
Fano 부등식과 조건부 엔트로피의 subadditivity로

```text
H(V | S)
  <= sum_i H(V_i | S)
  <= n [h2(epsilon) + epsilon log2(r-1)]
```

이다. `S=Write(V)`가 `M` bit 상태이면

```text
M >= I(V;S)
  >= n [log2(r) - h2(epsilon) - epsilon log2(r-1)].
```

즉 작은 오류를 허용해도 독립 relation을 임의 query로 읽는 상태비용은 `n`에 선형이다.
실수 정밀도·위상·spike timing에 정보를 숨기면 그 유효 bit 수가 이 `M`에 포함된다.

## 무엇이 실제로 남는가

하한의 유일한 탈출은 자연 relation 값이 독립·uniform이 아니라 canonical GLIM의 부분구조
`Z` 아래에서 조건부 엔트로피가 작다는 가정이다. 이때 필요한 평균 정보량의 목표형은

```text
M / n >= H(V_i | Z, learned law)
```

이며 GLIM 후보가 되려면 matched code보다 실제로 더 작아야 한다.

```text
H(V | Z_GLIM, learned law)
  < H(V | Z_SHUFFLE/TOKEN, matched law).
```

전체 GLIM code는 문자와 가역이므로 차이를 만들지 못한다. 차이를 만들 수 있는 것은
자음/모음/종성, 조립 위치, legal transition 같은 **공유 가능한 부분연산**이 비국소
relation residual을 예측하는 경우뿐이다.

## 다음 탐색축

새 memory 이름을 더 만드는 대신 다음 직접증거만 찾는다.

1. 자연 원문에서 GLIM 부분연산을 side information으로 쓸 때 비국소 residual entropy가
   matched SHUFFLE/TOKEN보다 감소한다.
2. 그 감소가 row별 예외 장부가 아니라 하나의 반복 가능한 `Compose` 법칙으로 구현된다.
3. 같은 법칙이 next-loss로 address와 inverse query를 함께 만든다.

## 판정

`NO_NEW_HYPOTHESIS`는 reversible/adjoint/involutive memory 재명명의 코드·GPU만 닫는다.
left-inverse 조건은 새 비장부 통로가 아니며, 활성 탐색은 자연 조건부 엔트로피의 GLIM 고유
감소와 그것을 실행하는 비동형 `Compose` 연산을 찾는 방향으로 계속한다.

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE10_CONDITIONAL_NO_GO_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE49_FRONTIER_LOCK_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE57_2026_BINDING_MECHANISM_TRIAGE_2026-08-29.md`
