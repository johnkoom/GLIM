# GLIM3-712 GFBM 사전설계

이름: **GLIM Frame Bitstream Model**.

기존 실험은 GLIM58을 벡터·cluster·token factor로 번역한 뒤 일반 모델에 넣었다. 712는
번역 자체를 없앤다. 각 원문 문자를 손실 없는 고정 64-bit frame으로 직렬화하고,
직전 64 raw bits가 다음 bit를 직접 예측한다.

## frame

- 한글: `1 | canonical GLIM58 | 00000`.
- 비한글 13종: `0 | special index | zero padding`.
- 전 1,817 codeword는 유일하고 64-bit 고정길이라 exact decode 가능하다.

## bit engine

- order-20 exact binary KT count table.
- order-64 sparse open-addressed KT table.
- order-64 context가 2회 이상이면 사용하고 아니면 order-20→global bit prior로 backoff.
- train 뒤 table을 동결하고 untouched validation bitstream의 원문 문자당 BPC를 잰다.
- float vector, embedding, softmax, Transformer/RWKV 몸통이 없다.

직전 64 bits는 frame 첫 비트에서는 정확히 직전 글자이고, frame 안으로 들어갈수록 직전
글자의 suffix와 현재 GLIM prefix가 된다. 즉 시간관계와 부분주소가 같은 bit register에서
분리되지 않고 계산된다.

## 팔

- `TRUE`: canonical GLIM frame.
- `SHUFFLE`: 한글 codeword multiset을 train 빈도 8분위 안에서 100% 이동.
- `TOKEN`: 같은 한글 codeword multiset을 전역 무작위 이동.
- `TOKEN_BIGRAM`: 원문 token-ID bigram, unigram Dirichlet-64 기준.

세 bit 팔은 codeword multiset, frame 길이, hash budget, smoothing, bit schedule이 같다.
train 1M / untouched validation 200K에서 다음을 전부 통과해야 10M/2M 및 3시드를 연다.

```text
SHUFFLE_BPC - TRUE_BPC >= 0.15
TOKEN_BPC - TRUE_BPC >= 0.15
TRUE_BPC - TOKEN_BIGRAM_BPC <= 0.15
TRUE_BPC <= 5.25
hash insertion drop rate < 0.01
unique/decode, multiset, finite, provenance audit PASS
```

실패하면 hash 크기, min-count, bit order, frame padding을 조정하지 않고 raw-frame bitstream
계열을 닫는다. 통과하면 packed CPU/BMMA 온라인 엔진과 동일시간 Transformer 비교를
연다. 외부 pretrained model·weight·embedding·teacher는 없다.

## 중복 경계

CTW·PPM·prediction suffix tree 자체는 기존 연구다. 712의 발명 질문은 그 범용 알고리즘이
아니라 **GLIM의 가역 조립 frame 배열이 동일 codeword 집합의 재배열보다 시간 bitstream
확률을 소유하는가**다.
