# GLIM Field Conv 100K -> 400K scale slope 사전설계

100K 절대 gate는 실패했고 field+memory도 alpha 0이었다. 그러나 TRUE/TOKEN 격차가
`+1.04182 BPC`라 canonical GLIM field 소유신호는 크다. 사용자 가설대로 초기 절대값이
아니라 동일 모델의 데이터 scaling 기울기를 별도 검사한다.

- architecture/channels/seq/batch/lr/kernel/dilation 전부 100K와 동일.
- train chars와 steps만 정확히 4배: 400K, 3,200 steps.
- TRUE/TOKEN 동일 init·schedule을 두 GPU에서 병렬 실행.
- test는 같은 untouched val[:25K].

다음 둘을 모두 만족할 때만 1M을 연다.

- TRUE 100K->400K BPC 개선 `>=0.50`.
- `field_TRUE - exact_bigram` 격차가 100K보다 `>=0.25` 축소.
- TOKEN-TRUE 소유격차 `>=0.50` 유지, finite.

실패하면 field 계열을 최종 폐기한다.
