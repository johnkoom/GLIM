# GLIM4-A Rational Posterior Palette TRUE 100M oracle 사전등록

날짜: 2026-08-30  
상태: 실행 전 고정

## SDTL 이후 다시 열린 가설

Cycle92는 같은 확률을 내는 count row를 palette로 합쳐도 exact membership 비용이 남는다고 닫았다.
SDTL은 overlap stream의 address를 실제로 압축해 그 전제를 바꿨다. 이제 frozen LCC의 Read가 쓰는 것은
count pair 자체가 아니라 다음 KT 확률뿐이다.

```text
p(1|k) = (one + 0.5) / (zero + one + 1)
       = (2*one + 1) / (2*(zero + one + 1))
```

분자·분모를 gcd로 기약한 동일 rational은 count가 달라도 exact 같은 posterior다. 따라서 모든 row를
`reduced numerator/denominator palette ID`로 바꾸면 frozen prediction과 BPC를 bit-exact rational 수준에서
보존하면서 value 자유도를 줄일 수 있다.

## 고정 oracle

1. 봉인 TRUE 100M의 full zero/one count를 overflow sidecar까지 복원한다.
2. 각 row의 KT rational을 gcd로 기약하고 uint32 numerator/denominator pair로 만든다.
3. 전체 palette frequency를 exact count한다.
4. frequency rank를 다음 고정 tier로 저장한다고 회계한다.

```text
rank 0..15       : 4-bit local ID
rank 16..255     : 8-bit local ID
rank 256..65535  : 16-bit local ID
remaining        : 32-bit local ID
row tag          : 2 bit
random access    : 512-row class cumulative uint32[4]
palette          : uint32 numerator + uint32 denominator
```

shard/tier/block/width는 결과 뒤 바꾸지 않는다. 이번 oracle은 codec 구현이나 latency 측정을 하지 않는다.

## gate

- 41,313,682 row 전부 기약분수 생성·frequency conservation exact
- numerator/denominator 모두 uint32 범위, denominator nonzero
- 예상 RPP value bytes `<=40,000,000`
- 기존 SDTL address/prefix와 합친 예상 total `<=80,000,000 B`
- 기존 실제 total `105,325,805 B` 대비 `>=20%` 감소
- peak RSS `<=2 GiB`, elapsed `<=10분`

통과할 때만 actual mmap codec과 전수 reload/query exact, p95 latency를 별도 사전등록한다. 이는 generic frozen
posterior codec이며 의미·BPC 향상·GLIM canonical ownership 주장이 아니다. online Write는 count delta에 하고
offline freeze 때 palette를 재구축해야 한다.
