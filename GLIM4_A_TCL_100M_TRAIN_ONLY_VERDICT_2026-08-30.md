# GLIM4-A/TCL 100M train-only 판정

날짜: 2026-08-30  
판정: `PROMOTE_GENERIC_TCL_STORAGE_ONLY__NO_GLIM_OWNERSHIP`

## 결과

TCL은 64비트 rolling context의 고정 전이
`succ(k,b)=(k<<1)|b`와 live-key membership을 count codec의 side information으로 썼다.
세 arm 모두 모든 count pair를 완전 복호화했고 prediction 식은 바꾸지 않았다.

| arm | 현재 resident | TCL 추정 resident | 절약 | value 비율 | topology gain |
|---|---:|---:|---:|---:|---:|
| TRUE | 504,173,777 B | 374,777,354 B | 129,396,423 B | 0.2170x | +1.8119 bit/row |
| SHUFFLE | 486,841,517 B | 361,877,007 B | 124,964,510 B | 0.2164x | +1.8352 bit/row |
| TOKEN | 419,172,581 B | 312,341,826 B | 106,830,755 B | 0.2198x | +1.9123 bit/row |

TRUE live row의 84.67%가 pure count였고 88.20%는 successor 하나만 live였다. 그 unique
successor 중 반대 bit가 실제로도 0인 비율은 94.95%였다. 따라서 key graph가 count value의
일부를 실제로 결정했고, matched varint+zlib보다도 1.8119 bit/row를 더 줄였다.

## Gate

- full decoded count parity: 세 arm PASS
- TCL value bytes `<=0.60x`: 세 arm PASS
- total resident `<=0.87x`: 세 arm PASS
- topology gain `>=0.10 bit/row`: 세 arm PASS
- canonical ownership: FAIL

TRUE topology gain은 가장 강한 TOKEN보다 `-0.100356 bit/row`였다. 즉 이 압축 성공은
canonical GLIM 고유성이 아니라 일반 binary rolling-context graph의 전이 중복에서 왔다.

## 정확한 승격선

맞음:

- LCC count 장부를 확률손실 없이 약 25.5% 더 줄일 수 있는 새 exact storage compiler다.
- 단순 uint8 교체가 아니라 decoder가 이미 가진 successor membership을 side information으로
  사용한 비동형 value codec이다.

틀림:

- GLIM 고유 학습 알고리즘이 새로 생겼다는 주장.
- 전체 key-set 정보하한이나 Transformer 크기를 해결했다는 주장.
- production random-read 속도까지 검증됐다는 주장.

따라서 TCL은 A 경로의 generic 장부 backend로 보존한다. GLIM-P 승격에는 쓰지 않는다.

## 무결성

- prereg SHA-256: `9c622e7f3d9b6f89b35caef8cb7d2543d71661381f4d1fba06623d5b0c6d8bc6`
- code SHA-256: `3fb4d4b2bb551191e543b1b96e32baf41be1e0409ba8b76eaf45f6fd0bf76da2`
- result SHA-256: `3f79e0ec11ff4c40c2a60fccb22abc1c4ffd87f3685b374c142dc7a4423341c`
- CPU elapsed: 138.03초
- GPU, 새 학습, validation 열람: 없음

