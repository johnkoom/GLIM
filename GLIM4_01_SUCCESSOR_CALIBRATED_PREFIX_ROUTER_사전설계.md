# GLIM4-01 Successor-Calibrated Prefix Router 사전설계

계층형 자모 prefix induction은 TRUE gain `0.104135`, SHUFFLE margin `0.111005`와 강한
순열 인과를 통과했지만, 후보를 같은 무게로 평균해 TOKEN margin이 `0.059193`에 머물렀다.
다음 문제는 주소 존재가 아니라 **어떤 구조 관계의 후속 bit를 믿을지**다.

새 라우터는 Hamming/XOR나 벡터 attention을 쓰지 않는다. order64 residual train에서 각
`(grammar node, 7개 자모-prefix family, prefix 깊이, 거리대)`가 가리킨 후속 raw bit의
Newton 잔차를 작은 장부에 센다. 추론 때 최근 64글자의 후보는 자기 구조 bucket의 봉인된
잔차값으로 직접 투표한다.

- 값 전체가 order64 밖인 후보만 사용한다.
- 완전한 두 codeword 문맥은 제외한다.
- 현재 생성 prefix와 합법적으로 이어지는 후보 bit만 사용한다.
- 후보 수가 많아도 family별 평균 뒤 family 평균을 내므로 조회 중복이 세기를 부풀리지 않는다.
- 장부는 최대 64 grammar node × 7 family × 6 깊이 × 4 거리뿐이다.

TRUE/SHUFFLE/TOKEN은 각자 동일 공식과 동일 최대 장부·조회량으로 train한다. calibration은
전역 alpha 하나만 고르고 test에서 라우터 correction을 grammar node 안에서 순열한다.
1M 통과선은 TRUE gain `>=0.10 BPC`, 순열 CI95 양수, SHUFFLE/TOKEN margin 각각
`>=0.10`, 장부 `<=4 MiB`다. 통과 전 규모 확대나 4-02 승격은 금지한다.

