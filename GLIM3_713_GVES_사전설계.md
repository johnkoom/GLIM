# GLIM3-713 GVES 사전설계

이름: **GLIM Variable Executable Stream**.

GLIM58은 충돌 없는 저장형식이라 각 slot 뒤에 많은 zero padding이 있다. 713은 저장
비트를 시간으로 착각하지 않고, 디코더가 실제로 실행하는 길이와 payload만 흘린다.

## 가역 실행어

한글:

```text
1 | cho_len:5 | cho_payload |
    jung_len:4 | jung_payload |
    jong_len:5 | jong_payload
```

비한글 13종은 `0 | special_id:4`다. 각 codeword는 최대 59 bits, 길이 prefix로 exact
decode되며 padding bit는 없다.

order-20 exact KT + order-64 sparse KT backoff는 712와 동일하다. 단지 한 문자의 실제
code length만큼만 clock이 흐른다. TRUE, 빈도대 SHUFFLE, 전역 TOKEN은 codeword와 length
쌍의 multiset을 그대로 공유한다.

1M/200K 문턱:

```text
SHUFFLE_BPC - TRUE_BPC >= 0.15
TOKEN_BPC - TRUE_BPC >= 0.15
TRUE_BPC - TOKEN_BIGRAM_BPC <= 0.15
TRUE_BPC <= 5.25
hash drop < 0.01, exact decode, length/codeword multiset, finite PASS
```

실패하면 payload 기호화, length 폭, context order, smoothing을 조정하지 않고 raw GLIM
bitstream 계열을 종료한다. 통과할 때만 10M/2M 3시드와 packed 실행을 연다. 외부
pretrained model·weight·embedding·teacher는 없다.
