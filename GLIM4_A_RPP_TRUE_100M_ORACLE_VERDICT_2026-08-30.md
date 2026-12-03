# GLIM4-A RPP TRUE 100M oracle 판정

날짜: 2026-08-30  
판정: `KILL_RPP_TIER_CODEC__POSTERIOR_PALETTE_SIGNAL_CONFIRMED`

## 실제 결과

```text
rows                         41,313,682
unique KT rationals             251,238
top-16 coverage                  60.420%
top-256 coverage                 89.542%
top-65536 coverage               99.484%
palette entropy                6.846400 bits/row
entropy payload lower bound   35,356,250 B

fixed tier value estimate     47,214,213 B
combined estimate             87,182,771 B
old actual combined          105,325,805 B
reduction                         17.226%
```

41,313,682 row의 overflow 포함 count를 모두 기약 KT rational로 바꿨고 frequency conservation,
gcd reduction, uint32 범위를 exact 통과했다. 그러나 사전등록의 value `<=40MB`, combined `<=80MB`,
감소 `>=20%`를 모두 실패했다. 따라서 4/8/16/32-bit rank tier codec 구현은 금지한다.

실패 원인은 palette 부재가 아니다. 행당 2-bit tag가 `10.33MB`이고 tier payload가 `33.58MB`라
측정 엔트로피 하한보다 `11.86MB` 컸다. posterior palette 자체는 강하게 존재한다.

## 판정

```text
맞음:
  서로 다른 count pair가 같은 exact KT posterior를 대량 공유한다.

틀림:
  TVC와 같은 2-bit tag tier만으로 total 80MB를 통과한다.

미확인:
  block entropy stream이 random access overhead를 포함하고도 80MB와 latency gate를 통과한다.
```

다음 후보는 tier 폭 조정이 아니라 variable-length entropy stream과 block offset을 쓰는 비동형 codec으로만
분리한다. prediction/BPC는 그대로이며 generic frozen-value storage라는 경계도 유지한다.
