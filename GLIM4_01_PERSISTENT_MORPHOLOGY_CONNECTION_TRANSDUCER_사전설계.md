# GLIM4-01 persistent morphology connection transducer 사전설계

- exact word 주소와 outgoing-state 군집은 둘 다 연결 순개선에 실패했다. 이번 판은 단어를 외우거나 임의 class로 뭉치지 않는다.
- 각 word-path 끝 글자의 초·중·종 canonical 3-bit 부분주소와 단어 길이대만 **지속 상태**로 남긴다. 다음 word-path 전체가 끝날 때까지 이 상태가 사라지지 않는다.
- `(직전 끝형태, 현재 prefix bits)`와 `(직전 두 단어 끝형태, 현재 prefix bits)`의 다음 0/1 횟수를 짧은 것에서 긴 것으로 backoff한다.
- order64가 현재 단어 안으로 들어가며 이전 단어를 잊는 문제를 word boundary 상태로 해결한다. word ID, embedding, vector, Transformer는 없다.
- train 1M, table `2^23`, Bloom `2^27`, calibration `val[450,000:462,500]`, test `val[462,500:512,500]`.
- 통과: full-base >= 0.20, 연결-local >= 0.10, 두 번째 상태 >= 0.01, SHUFFLE/TOKEN 마진 >= 0.10, drop < 0.10, finite. 실패하면 형태 문턱 조절을 반복하지 않는다.

