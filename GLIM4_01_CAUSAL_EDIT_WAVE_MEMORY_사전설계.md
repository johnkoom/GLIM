# GLIM4-01 Causal Edit-Wave Memory 사전설계

고정 offset 지속공명은 복사에는 강했지만 TOKEN도 같은 이득을 얻었다. 반대로 32개 phase를
완전히 고정하고 exact raw track을 제외하면 장거리 순효과가 `0.001116 BPC`로 사라졌다.
가변길이 초·중·종 payload 사이에서는 대응 비트의 offset이 중간에 움직이므로, 고정 대각선
자체가 canonical 부분관계를 끊는다는 새 원인 가설이다.

새 상태는 최근 2,048비트의 각 offset에 8-bit 정수 공명 점수를 둔다. 새 비트가 들어오면
각 점수는 같은 offset뿐 아니라 이웃 offset에서 한 칸 이동할 수 있다.

- 같은 semantic phase와 같은 raw bit: `+2`
- 같은 phase지만 다른 raw bit: `+0`
- phase가 다름: `-2`
- 이웃 offset 이동: `-1`
- 음수는 0, 최대 255로 포화

별도 exact 상태와 **한 번 이상 치환/offset 이동을 겪은 structural 상태**를 분리한다.
예측은 structural 상태 hard top-4의 과거 다음 raw bit 정수표만 쓴다. 따라서 exact 반복복사
자체는 새 lane의 성과로 계산되지 않는다. 연산은 equality, add/subtract, max, shift, top-k뿐이며
token ID, embedding, vector attention, 외부 모델은 없다.

- 10M base order64 table `2^25`, memory 2,048, 최소거리 64, top-4.
- scout calibration `val[0:2,500]`, test `val[2,500:12,500]`; TRUE/SHUFFLE/TOKEN 동일.
- 통과문: TRUE base 개선 `>=0.05 BPC`, TRUE gain이 SHUFFLE보다 `>=0.01`, TOKEN보다
  `>=0.02 BPC`, active coverage 양수, controls moved=1/pair multiset 동일, finite.
- 통과하면 더 큰 독립 test와 persistent binary local floor 결합을 열고, 실패하면 edit-wave
  점수 숫자를 튜닝하지 않는다.

