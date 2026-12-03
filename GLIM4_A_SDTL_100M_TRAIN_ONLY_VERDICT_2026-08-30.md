# GLIM4-A/SDTL 100M train-only topology oracle 판정

날짜: 2026-08-30  
판정: `READY_FOR_GENERIC_EXACT_SDTL_CODEC_BUILD__NO_CANONICAL_OWNERSHIP`

## 결과

| arm | 현재 TCL | SDTL 보수투영 | 비율 | topology bit/live row |
|---|---:|---:|---:|---:|
| TRUE | 374,777,354 B | 93,781,636 B | 0.25023x | 9.58786 |
| SHUFFLE | 361,877,007 B | 90,019,623 B | 0.24876x | 9.45007 |
| TOKEN | 312,341,826 B | 77,032,407 B | 0.24663x | 9.00463 |

TRUE에서 raw uint64 key 330,509,456 B를 대체하는 projected topology는 49,513,738 B다.
양의 원 edge 47,645,993개에 source/sink dummy를 더한 augmented edge는 67,183,072개로
`1.41005x`였고, 단절 폭증 gate를 통과했다.

모든 accounting invariant와 네 engineering gate가 통과했다. 따라서 BOSS/SBWT 계열의 실제
exact membership codec을 만들 공학적 자격은 있다.

## 경계

93.78MB는 `4 bit/augmented edge + 25% rank/select + node marker`로 계산한 보수적
**투영값**이다. 아직 실제 codec 파일, bit-exact lookup, random-read latency 실측값이 아니다.

TRUE topology는 best control보다 `0.58323 bit/live row` 더 컸다. 따라서 이 압축원리는
canonical GLIM 고유성이 아니라 모든 binary overlap stream에 적용되는 generic storage다.
예측확률과 BPC도 LCC와 동일하므로 의미기관·Transformer 승리로 승격하지 않는다.

## 다음 단계

1. 작은 합성 graph에서 exact label search/count roundtrip을 먼저 통과한다.
2. 실제 codec bytes가 투영의 `1.25x` 안이고 모든 LCC query count가 bit-exact일 때만 100M을 만든다.
3. variable-order backoff나 PPM/CTW 튜닝은 열지 않는다.

## 무결성

- prereg SHA-256: `5e884ad6d0e3002a50895c268270fd71048d783da6c2d0669164a50a8843e0a5`
- code SHA-256: `479d86e01d65e4cd9d64808193e808f241ce87097473cc19ffb173441846dbdf`
- result SHA-256: `2401682e874c9b90c87c3f26ac8b284bcb4b2d4559dad7cc731e6f2755078a5a`

