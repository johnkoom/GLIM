# GLIM4-P/RPC 자연 1M full-loop 판정

날짜: 2026-08-31  
판정: `FATAL_IMPLEMENTATION`

## 핵심 결과

- U BPC: `6.011814652654517`
- D1+D2 log BPC: `5.927528714588756`
- relation delta BPC: `0.08428593806576146`
- validation scored symbols: `200000`
- failed implementation gates: `['all_four_arms_score_200k']`
- peak working set: `639967232` B
- artifact bytes: `311194637` B
- wall time: `2676.1984320000047` s
- GPU calls: `0`

## 주장 경계

이 실행은 자연 1M full-loop correctness와 generic relation delta만 판정한다. 
matched native-q/engineering control, GLIM 소유권, scale, Transformer 경쟁력은 미확인이다.

## 증거

- result SHA-256: `97af100f7b47dcb40ba941836f60a1859f57dc021eeaea90c599c3c5e8d6a5b3`
- code SHA-256: `390c53fa3fa4932972afb38cf1010e724d12f1bdbb9a14c874fbffb5f34e946e`
