# GLIM4-01 predictive quotient bit automaton 사전설계

## exact 연결 실패에서 바꾸는 한 가지

직전 word-path를 그대로 주소로 쓴 판은 local 대비 `+0.010879 BPC`뿐이었다. 연결 의미가 없는 게 아니라 같은 역할의 단어들이 서로 다른 exact 주소로 찢어진 것이 원인 가설이다.

- train의 각 word-path가 뒤에서 만난 다음 word-path의 첫 3 GLIM 비트 분포를 7개 이진 노드에서 센다.
- 각 노드의 다음 비트 성향을 `0 우세 / 중립 / 1 우세` 세 상태로 양자화한다.
- 같은 7노드 연결법칙을 가진 word-path들을 최대 2,187개의 **예측 동치상태**로 합친다. 이것은 embedding이나 단어 ID가 아니라 outgoing GLIM bit language가 같은 automaton state다.
- 실행 때 이전 word-path를 끝까지 흘려 해당 상태 하나로 들어가고, `(상태, 현재 prefix bits)` successor trie가 다음 비트를 낸다. 2개 이전 상태의 조합도 같은 방식으로 backoff한다.
- local prefix rail, 저장량, alpha, TRUE/SHUFFLE/TOKEN 대조는 그대로 둔다.

## 1M 봉인 문

- state map `2^20`, successor table `2^23`, Bloom `2^27 bit`, state 최소 outgoing 4회.
- calibration `val[387,500:400,000]`, test `val[400,000:450,000]`.
- full-base >= 0.20 BPC, quotient connection이 local보다 >= 0.10, 2-state가 1-state보다 >= 0.01, 상태 coverage >= 0.70, SHUFFLE/TOKEN 마진 >= 0.10, drop < 0.10, finite.
- 실패 시 class 수나 양자화 문턱 숫자놀음은 반복하지 않는다.

