# GLIM4-01 -> 02 Boolean state gate 사전설계

## 후보 연산

상태와 학습 가중치를 추론 시점에 모두 `-1/+1`로 둔다.

- 선형 합: `dot = 2 * XNOR_popcount(state, weight) - width`
- 후보 상태: binary threshold law
- 보존/쓰기: binary gate가 고르는 Boolean MUX
- 출력: binary XNOR readout과 한 개의 scale/bias
- 학습: 실수 shadow weight에 straight-through gradient, forward는 항상 binary

## 모델 제작 전 게이트

서로 독립된 새 난수열에서 다음 세 법칙을 각각 학습한다.

- `COPY32`: 32칸 전 bit 복원
- `XOR7_31`: 7칸 전과 31칸 전 bit XOR
- `PREFIX_PARITY`: 현재까지 전체 bit XOR

각 task unseen accuracy `>=0.98`, hidden/forward weight binary, XNOR 식 exact, finite를 모두
통과해야 자연 GLIM bitstream 모델을 만든다. 실패하면 폭·step 인접조정을 하지 않고
Boolean MUX recurrence를 폐기한다.

이 연산과 완성 모델이 함께 통과할 때만 GLIM4-02 번호를 부여한다.
