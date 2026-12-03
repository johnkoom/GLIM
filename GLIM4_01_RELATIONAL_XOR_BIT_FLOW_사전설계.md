# GLIM4-01 Relational XOR Bit-Flow 사전설계

State-512의 9~16글자 추가영역은 causal shuffle CI가 0을 걸쳐 폐기했다. 병목은 길이가
아니라 관계 후보일 수 있다. C5X tree의 feature ranking은 단일 bit 상관부터 보므로,
XOR처럼 각 입력 bit 단독 상관은 0이지만 둘의 관계만 예측적인 법칙을 놓친다.

모델 상태는 C5X와 같은 256 raw bit/8 boundary slot이다. 각 인접 과거 글자쌍 `(1,2)`부터
`(7,8)`까지 동일한 `bit_from_end`의 XOR와 both-valid bit를 추가한다. learner, OOF residual,
grammar, calibration, generation 계약은 C5X 그대로다. 모델 feature만 확장되므로 01이다.

100k에서 C5X `6.860812`를 이기고 relation split이 실제 선택될 때만 relation-only causal
ablation과 규모곡선을 연다. 실패하면 AND/XNOR/3항 인접변형은 실행하지 않는다.
