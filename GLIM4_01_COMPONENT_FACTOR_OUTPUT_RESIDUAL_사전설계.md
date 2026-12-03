# GLIM4-01 Component-Factor Output Residual 사전설계

자모-prefix 장거리 주소는 인과 신호를 만들었지만 raw next-bit 투표만으로는 canonical GLIM의
큰 조합 이점을 다 쓰지 못했다. 반면 과거 sequential jamo 출력은 TOKEN과 `0.89 BPC`를
벌렸지만 절대 BPC가 낮았다. 이번 진단은 강한 order64 바닥을 버리지 않고 출력 조합 이점만
작은 확률 전문가로 붙일 수 있는지 분리한다.

residual 500K에서 다음 open-grammar 확률을 직접 센다.

`P(flag|prev) · P(초|prev 중,종) · P(중|prev 중,종,초) · P(종|prev 종,초,중)`

주소와 값은 모두 variable GLIM code에서 파싱한 자모 bit path이며 완성 문자 ID table은
쓰지 않는다. 19×21×28 전체 합법 조합과 special 분포로 정확히 정규화된다. order64가 만든
완성 codeword 확률과 calibration에서 문자 단위 확률 혼합 하나만 고른다.

TRUE/SHUFFLE/TOKEN은 동일 count 배열과 smoothing을 쓴다. 1M 용량 게이트는 TRUE gain
`>=0.10 BPC`, SHUFFLE/TOKEN margin 각각 `>=0.10`, alpha 양수, 정확 정규화와 count memory
`<=16 MiB`다. 이 판은 출력 소유권 진단이며 통과해야 장거리 구조주소를 factor context에
결합한다.

