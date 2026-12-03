# GLIM4-02 Möbius-Dual Binding 사전 환원 감사

작성일: 2026-08-28  
판정: `REJECT_BEFORE_CODE__PREFIX_INTERFERENCE_IS_REMOVED_BUT_RELATION_CAPACITY_IS_STILL_RLS`

## 후보 하나

BITPS의 겹침을 두 단계로 없애는 후보를 심사했다.

1. 합법 GLIM prefix tree를 Möbius/Haar 좌표로 바꿔 부모·자식 prefix의 중복을 제거한다.
2. 주소와 prefix의 결합키 `z`에 대해 Gram 역행렬을 유지해, 단순 dot read 대신 dual-basis
   read로 다른 write의 누설을 빼낸다.

```text
m(p) = GLIM legal-prefix tree의 Möbius/Haar 좌표
z_i  = k(address_i) tensor m(prefix_i)
G_t  = lambda I + sum_i z_i z_i^T
B_t  = sum_i value_i z_i^T
Read(z_q) = B_t G_t^+ z_q
```

## 여섯 식

```text
State:       S_t = (G_t, B_t, current legal prefix)
Write(a,v):  G <- G + zz^T, B <- B + vz^T
Compose:     구간 안의 충분한 z가 이미 만들어졌다는 조건에서 G/B를 합산
Read(q,S):   B G^+ z_q
Credit:      next-branch loss를 key/value 생성식과 residual write에 전달
LegalOutput: legal GLIM prefix의 가능한 두 자식만 공동 정규화
```

## 실제로 고치는 것

- Möbius 좌표는 같은 글자의 짧은 prefix와 긴 prefix가 중복해서 겹치는 문제를 정확히 줄인다.
- dual read는 저장키가 선형독립이고 그 수가 좌표 차원 이하일 때 BITPS의 cross-talk를
  수학적으로 제거할 수 있다.

즉 BITPS의 즉시 실패 원인에는 정확히 맞는 수리다.

## 치명적 환원

그러나 `B G^+ q`는 좌표만 GLIM으로 바꾼 최소제곱/RLS/fast-weight memory다.

```text
W_t = V_t Z_t^T (Z_t Z_t^T + lambda I)^-1
Read(q) = W_t q
```

관계 수가 상태 rank를 넘거나 key가 종속이면 서로 다른 관계는 다시 같은 해로 압축된다.
이를 막으려면 좌표 차원 또는 별도 slot을 관계 수와 함께 늘려야 한다. 그러면 관계기억
삼중 딜레마의 가변 장부 쪽으로 돌아간다. Möbius 변환은 prefix 중복만 제거할 뿐 자연어
주소의 독립 관계 수를 줄이지 않는다.

또한 구간 `A`, `B`를 각각 요약한 뒤 `A++B`에서 새로 생기는 cross-boundary 주소 `z`는
단순 `G/B` 합산으로 만들 수 없다. 그것까지 보존하려면 경계 원문이나 별도 전이연산자를
남겨야 하며, 다시 table 또는 recurrent/fast-weight 계열이다.

## GLIM 소유권 사전증거

- `GLIM4_02_BITPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-28.md`: prefix read는
  움직였지만 주소·내용 절제는 모두 무반응이었다.
- `GLIM4_02_ORTHOGONAL_RELATION_STATE_PRE_EXPERIMENT_REDUCTION_2026-08-27.md`: online
  QR/Gram 보정은 이미 RLS 좌표변환으로 환원됐다.
- `GLIM3_702_GHOLT_ORTHOGONAL_BASIS_AUDIT.json`: canonical GLIM 직교변환은 부분이웃
  transport를 만들었지만 관계기억·자연 LM은 검증하지 않았다.
- `GLIM4_01_PROGRAM_LOGIT_COMPRESSIBILITY_ORACLE_20260826.json`: canonical prefix tree는
  학습된 lexical row를 SHUFFLE보다 더 희소하게 만들지 못했다.

따라서 완화된 신규성 기준으로도 통과하지 못한다. 알려진 RLS 부품을 썼기 때문이 아니라,
그 부품을 배치한 뒤에도 **동시 관계 수가 늘 때 식별성을 유지시키는 새 불변량이 없기**
때문이다.

## 기본가설 재감사

유지:

```text
임의 관계를 고정 작은 상태에 충돌 없이 넣을 수는 없다.
살아남을 길은 자연자료의 많은 관계가 소수의 재사용 법칙으로 줄어든다는 증거뿐이다.
```

수정:

```text
간섭 제거 연산을 먼저 발명한다
```

만으로는 부족하다. 앞으로는 다음 순서여야 한다.

```text
train-only 자연자료에서 재사용 법칙의 큰 적용질량을 먼저 확인
-> 그 법칙에만 맞는 보존식 설계
-> 한 번의 인과 실험
```

## 결정

코드와 학습 실험은 열지 않는다. Möbius 폭, Gram 정규화, rank, decay를 바꾸는 재시험도
금지한다. 다음 후보는 자연 한국어의 어떤 관계군이 개별 장부 없이 같은 법칙을 공유하는지
먼저 수치로 증명해야 한다.
