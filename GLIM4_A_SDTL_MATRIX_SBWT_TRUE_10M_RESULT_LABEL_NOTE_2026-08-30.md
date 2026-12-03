# GLIM4-A SDTL TRUE 10M result label note

`GLIM4_A_SDTL_MATRIX_SBWT_TRUE_10M_RESULT_20260830.json`의 schema, input, output,
live rows, claim boundary는 모두 10M을 정확히 가리킨다. 단 verdict 문자열만 기존 상수
`PASS_SDTL_MATRIX_SBWT_TRUE_1M_REFERENCE_BUILD`가 남았다.

이는 결과를 바꾸지 않는 표기 버그다. 모든 gate가 true이므로 의미상 판정은
`PASS_SDTL_MATRIX_SBWT_TRUE_10M_REFERENCE_BUILD`다. 원 result는 사후 수정하지 않았고 이후
builder의 verdict label 생성만 scale-aware로 고쳤다.
