# GLIM4-01 Complete XOR Relation Graph 사전설계

인접 XOR residual은 25k→1M에서 제거효과가 +0.00169→+0.01836으로 증가했고 1M BPC를
6.50414까지 낮췄다. 같은 256-bit/8-slot 상태와 같은 격리 residual learner를 유지한 채,
관계 모델만 인접 7개 edge에서 8글자 슬롯의 모든 28개 pair edge로 확장한다.

각 edge는 동일 bit_from_end의 XOR와 both-valid 두 bit만 가진다. 100k에서 인접모델
6.828498을 이기고 distance>=2 edge split이 선택될 때만 비인접관계 인과감사와 곡선을 연다.
실패하면 pair 종류·edge subset 인접변형은 실행하지 않는다.
