# GLIM4-01 C5X State-512 사전설계

C5X의 학습 알고리즘·grammar·경계정렬·교차잔차 계약은 고정한다. 모델의 raw tape만
256 bit/최대 8글자에서 512 bit/최대 16글자로 확장한다. 모델만 바뀌고 알고리즘은 같으므로
GLIM4-01을 유지한다.

100k 한 점에서 아래를 동시에 만족할 때만 규모곡선을 연다.

- 기존 C5X-256 100k `6.860812`보다 개선.
- FAR(6~16) residual weight 양수 또는 `char_back>=4` shuffle CI95 양수.
- TRUE가 SHUFFLE 우위, 합법 생성.

실패하면 state 폭·12/20/24글자 인접 변형은 실행하지 않는다.
