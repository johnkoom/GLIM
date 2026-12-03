# GLIM3 695 CPTRM 사전설계

**Compositional Partial-address Tensor Recurrent Memory**

초19·중21·종28 bank를 직접 펼치지 않는다. 각 부분주소를 길이 8의 고정 bipolar
code로 바꾸고 `code ⊗ contextual value`를 로그 시간기저 상태에 중첩한다. query는
예측한 부분주소 code로 그 상태를 contraction한다. 네 domain의 causal convolution은
한 번의 FFT로 합친다.

TRUE/GI/SHUFFLE는 같은 파라미터·상태·연산을 쓴다. 승격선은 694와 동일하다:
파라미터 `±0.5%`, wall time `<=1.25x`, `TF-TRUE>=0.15`, `GI-TRUE>=0.15`,
TRUE가 SHUFFLE보다 나쁘지 않아야 한다. 실패 시 code 폭·반감기 튜닝은 없다.

