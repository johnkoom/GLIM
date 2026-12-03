# GLIM4-01 binary resonance memory 10M 사전설계

## 글림의 어텐션 후보

고정 주소·고정 convolution은 멀리 있는 것 중 **지금 필요한 것**을 고르지 못했다. 새 장치는 GLIM bitflow 안에서 학습되는 content-addressed memory다.

- 최근 64 raw bits와 deterministic phase bits를 128개의 이진 흐름으로 압축한다.
- 각 bit decision은 32-bit query/key를 hard sign으로 만든다.
- 현재 query와 64~512 bits 전 과거 key를 XNOR-popcount하고, 같은 GLIM phase 중 상위 4개만 고른다.
- 값은 그 과거 key 직후 실제 raw bit다. 선택된 네 비트가 현재 다음 비트에 투표한다.
- forward 선택은 hard top-4이며 backward에만 soft surrogate를 쓴다. inference는 binary key, XNOR-popcount, top-k, integer vote뿐이다.
- 문자/단어 ID, embedding, float hidden vector, Transformer/KV cache가 없다. 의미는 어느 과거 bitflow의 후속이 현재와 계속 맞았는지에서 학습된다.

## 봉인 시험

- order64 base 5M + resonance 학습 5M, channel128, query/key32, target 20.48M bits, fresh calibration `val[700,000:712,500]`, test `val[712,500:762,500]`.
- resonance와 parameter-identical cache-off local을 두 GPU에서 같은 seed로 학습한다.
- 통과: resonance-base >=0.10 BPC, resonance-local >=0.05, selected weight>0, cache gain nonzero, finite. 통과 전 대조군·40M 금지.

