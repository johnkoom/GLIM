# GLIM3-714 EGGP 사전설계

이름: **Exact GLIM Grammar Projection**.

713의 raw arithmetic code는 임의 bitstring 전체를 출력공간으로 삼는다. 714는 매 문자
경계에서 다음 합법 실행어 전부의 raw probability를 계산하고 합법 GLIM 언어 위에서
정확히 정규화한다.

```text
p_G(y | history)
  = p_bits(code(y) | history)
    / sum_{z in 11,172 Hangul + 13 specials} p_bits(code(z) | history)
```

합법 실행어는 prefix-free이고 전수 후보는 train/validation과 무관하게 Unicode 한글
조합 규칙으로 고정된다. TRUE/SHUFFLE/TOKEN은 같은 11,185 codeword 집합, 같은 bit
table, 같은 1M train, 같은 untouched validation 위치 1,024개를 쓴다. 각 arm에서 실제
token에 붙은 codeword만 다르다.

관문:

```text
SHUFFLE_BPC - TRUE_BPC >= 0.15
TOKEN_BPC - TRUE_BPC >= 0.15
TOKEN_BIGRAM_BPC - TRUE_BPC >= 0.10
TRUE grammar-normalization gain over raw >= 0.25 BPC
11,185 candidate probability finite, normalization error <= 1e-6
exact target-code membership, split/provenance, hash drop PASS
```

통과하면 GLIM bit grammar가 성능을 소유한 첫 출력 알고리즘으로 10M/2M·3시드·packed
GPU/CPU 판을 연다. 실패하면 raw GLIM bitstream과 grammar projection을 함께 종료한다.
외부 pretrained model·weight·embedding·teacher는 없다.
