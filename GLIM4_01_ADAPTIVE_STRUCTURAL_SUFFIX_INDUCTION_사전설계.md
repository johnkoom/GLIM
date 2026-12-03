# GLIM4-01 Adaptive Structural Suffix Induction 사전설계

고정 7주소는 먼 후보를 찾았지만 주소 길이가 항상 1~2글자라 일반 induction과 겹쳤다.
새 장부는 표를 키우지 않고, 현재 문맥과 과거 문맥이 공유하는 GLIM 부분 tape의 **가장 긴
경로**만 그때그때 선택한다.

- tape 6개: 초, 중, 종, 종→초 경계, 초+중, 중+종.
- 각 tape에서 최근 64글자를 훑어 최대 4글자 구조 suffix가 같은 과거 전이를 찾는다.
- 같은 완성 codeword suffix는 제외해 token identity 복사를 막는다.
- 값 글자가 order64 밖에 있고 현재 생성 prefix와 맞을 때만 다음 raw bit에 투표한다.
- 주소가 길어질수록 후보가 자동으로 줄며, 최장 경로 길이·후보 수·bit 장부·거리만 남긴다.

order64 base는 고정하고 grammar-node residual tree는 이 30개 장부 값만 진단한다.
TRUE/SHUFFLE/TOKEN은 동일 64글자·6 tape·최대경로4·조회/tree 예산을 쓴다. test에서 장부를
grammar node 안에서 순열한다.

1M 통과선은 TRUE gain `>=0.10 BPC`, base-logit 재보정보다 `>=0.02`, 순열 CI95 양수,
SHUFFLE/TOKEN margin 각각 `>=0.10`이다. 통과 후에도 정수/Boolean 회로 재현 전에는
규모 확대나 4-02 승격을 금지한다.

