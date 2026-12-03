# GLIM4-A RPPER TRUE 100M 사전등록

날짜: 2026-08-30  
상태: 실행 전 고정

## 실패원인에서 분리한 새 가설

RPP tier oracle은 exact posterior palette를 확인했지만 행당 2-bit tag 때문에 80MB gate를 실패했다.
RPPER(Rational Posterior Palette Entropy RANS)는 tier/tag를 쓰지 않고 palette rank의 실제 frequency를
block rANS로 부호화한다. 이것은 tier 폭 조정이 아니라 fixed-width class payload를 variable-length entropy
stream으로 바꾸는 별도 codec이다.

## 고정 형식

```text
palette: KT 기약분수, frequency 내림차순 rank, 각 항목 40 bit(20-bit numerator+20-bit denominator)
common symbols: rank 0..65534
escape symbol: rank >=65535
rANS scale: 20 bit
block: 512 rows
main block state/offset: uint32
rare local rank: fixed 3 bytes, block별 rare index uint32
normalized common/escape frequency: 3 bytes/symbol
```

frequency normalization은 모든 65,536 symbol에 1을 먼저 배정하고 남은 mass를 empirical frequency의
largest-remainder 방식으로 고정 배분한다. online Write는 count delta에 하고 offline freeze 때 codec을 재구축한다.

## gate

- 100M 41,313,682 row를 encode/reload/decode해 palette rank 전수 exact
- toy 1,024 row roundtrip exact, main/rare stream 전 block consumption exact
- palette numerator/denominator와 normalized frequency pack/unpack exact
- actual RPPER value artifact `<=40,000,000 B`
- SDTL address/prefix 포함 actual total `<=80,000,000 B`
- 기존 actual 105,325,805 B 대비 `>=20%` 감소
- random row full posterior read p95 `<=75us`
- peak RSS `<=2GiB`, elapsed `<=10분`

하나라도 실패하면 block·scale·common cutoff·packing을 바꿔 재실행하지 않는다. 통과해도 prediction/BPC와
semantic relation은 불변이며, generic frozen-posterior storage success로만 판정한다.
