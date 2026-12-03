# GLIM4-01 실행 비트흐름 스케일 판정

## 결론

GLIM3-713/714는 새 기준에서 폐기 대상이 아니라 GLIM4-01의 첫 절대 엔진이다.
가변 GLIM 실행어를 그대로 비트열로 학습하고 합법 GLIM 문법 위에서 정확 정규화했을 때,
학습량이 커질수록 문자 바이그램과의 격차를 역전했다.

| train chars | TRUE projected BPC | TOKEN | SHUFFLE | sampled bigram | bigram-TRUE |
|---:|---:|---:|---:|---:|---:|
| 100K | 6.326414 | 6.826642 | 6.853020 | 5.785820 | -0.540594 |
| 400K | 5.421521 | 5.650724 | 5.583533 | 5.102070 | -0.319451 |
| 1M | 4.982767 | 5.063326 | 5.167385 | 4.972407 | -0.010360 |
| 2M | 4.796816 | 4.846622 | 4.829463 | 4.926082 | +0.129266 |
| 4M | 4.540922 | 4.594783 | 4.643737 | 4.902950 | +0.362028 |
| 10M, table 2^24 | 4.197199 | 4.306996 | 4.356901 | 4.897559 | +0.700360 |
| 10M, table 2^25 | 4.204930 | 4.297086 | 4.345254 | 4.897559 | +0.692630 |
| 40M, table 2^26 | 3.824234 | 3.987041 | 3.909736 | 4.840289 | +1.016055 |

10M `2^24`는 TRUE hash load `0.9751`, drop `0.0543`으로 포화됐다. 포화를 제거한
`2^25`가 공정 판정값이다. 용량 증가판이 TRUE를 `0.00773 BPC` 악화시켰으므로 희귀
문맥을 더 저장하는 것 자체는 개선축이 아니었다.

원시 실행 비트흐름의 전체 200K 검증도 10M `2^25`에서 TRUE `4.316989`,
TOKEN `4.388034`, SHUFFLE `4.389514`, token bigram `4.777289`였다. 따라서 exact grammar
projection의 1,024 고정표본만으로 생긴 역전이 아니다.

## 판정

- 비트흐름 절대 엔진: **PASS**. 2M에서 문자 바이그램을 교차했고 10M에서 우위가 커졌다.
- GLIM 배열 소유권: **생존하나 미완성**. 10M 공정판에서 TOKEN `+0.09216`, SHUFFLE
  `+0.14032 BPC`다.
- GLIM4-02 승격: **금지**. 알고리즘과 완성 모델이 모두 교체·검증되지 않았다.
- 다음 허용축: raw 실행 tape와 초·중·종 role tape를 병렬 유지하는 직접 비트흐름
  학습. 단순 table 확대, fixed-order 조정, 부분주소 successor ledger 재탕은 금지한다.

40M 원시 전체 200K에서도 TRUE `3.888265`, TOKEN `4.000916`, SHUFFLE `3.947927`,
token bigram `4.740827`로 절대 우위 `+0.852562 BPC`를 냈다. exact grammar 1,024 고정
표본에서는 우위가 `+1.016055 BPC`였다.

128-bit 고정문맥은 10M 무포화 `2^28`에서 order64 부모를 `+0.047989 BPC`만 개선했고
TOKEN이 `+0.088423` 개선되어 소유권도 줄었다. 따라서 128/256 고정 order 확장은 닫는다.

## 근거

- `GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT.py`
- `GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT.py`
- `GLIM4_01_EXECUTABLE_GRAMMAR_SCALE_100K.json`
- `GLIM4_01_EXECUTABLE_GRAMMAR_SCALE_400K.json`
- `GLIM3_714_EGGP_1M_AUDIT.json`
- `GLIM4_01_EXECUTABLE_GRAMMAR_SCALE_2M.json`
- `GLIM4_01_EXECUTABLE_GRAMMAR_SCALE_4M.json`
- `GLIM4_01_EXECUTABLE_GRAMMAR_SCALE_10M.json`
- `GLIM4_01_EXECUTABLE_GRAMMAR_SCALE_10M_TABLE25.json`
- `GLIM4_01_EXECUTABLE_BITSTREAM_HASH_AUDIT_10M_TABLE25.json`
