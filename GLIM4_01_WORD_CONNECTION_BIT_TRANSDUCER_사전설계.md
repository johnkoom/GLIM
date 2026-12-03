# GLIM4-01 word-connection bit transducer 사전설계

## 발명점

의미를 글자 모양에서 억지로 찾지 않는다. 의미는 **앞 단어와 다음 단어의 연결 횟수**에서 배우고, 계산과 출력은 처음부터 끝까지 GLIM 실행 비트 경로로 한다.

- 공백 전까지 흘러온 GLIM 비트열 자체가 한 word-path다. 별도 단어 ID나 embedding을 만들지 않는다.
- 다음 word-path의 각 비트를 예측할 때 `(직전 1개/2개 word-path, 현재까지 실행된 prefix bits)`를 정수 주소로 조회한다.
- 주소값은 다음 0/1 횟수뿐이다. 현재 prefix만 보는 local rail에서 직전 1단어, 직전 2단어 순으로 신뢰도만큼 backoff한다.
- order64가 약 두 글자를 보는 것과 달리, word-path 경계로 압축해 여러 단어 연결을 조회한다. Transformer/attention/hidden vector/외부 모델은 없다.
- 희귀 연결은 Bloom에서 두 번째 관측부터 exact table로 승격해 단어마다 무한히 커지는 trie를 막는다.

## 1M 봉인 시험

- train 1M, table `2^23`, Bloom `2^27 bit`, base order64 table `2^23`.
- calibration `val[325,000:337,500]`, test `val[337,500:387,500]`.
- TRUE / 빈도대 SHUFFLE / TOKEN은 같은 비트 수, table, probe, smoothing, alpha grid를 쓴다.
- 통과: full-base >= 0.20 BPC, 단어연결 full-local >= 0.10, 2-word가 1-word보다 >= 0.01, SHUFFLE/TOKEN 마진 >= 0.10, context 사용 양수, drop < 0.10, finite.
- 실패 시 같은 exact word n-gram 크기 조절은 반복하지 않는다.

