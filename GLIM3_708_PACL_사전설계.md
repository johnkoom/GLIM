# GLIM3-708 PACL 사전설계

이름: **Predictive Address Crystal Lattice**.

707까지의 실패는 고정 Unicode 초중종 배열이 닫힌 어휘의 의미·다음글자 분포를 크게
소유하지 않는다는 데서 반복됐다. 708은 배열을 또 비틀지 않는다. GLIM의 핵심을
`고정 자모표`가 아니라 **여러 부분주소가 한 기호를 조립하고, 각 부분주소가 시간관계를
공유한다**는 계산 원리로 잡는다.

## 새 원리

train-only 앞 6M에서 각 한글 글자의 과거·미래 전이분포를 만든 뒤, validation을 보지
않고 세 개의 hard 주소축 `19/21/28`을 순차 residual clustering으로 결정화한다. 그 뒤
11,172개 조합에서 train-signature 최소왜곡 순으로 겹치지 않는 full tuple을 배정해
모든 글자의 조립주소를 유일하게 만든다. 각 글자는 세 정수주소만 가지며 float
embedding은 추론에 남지 않는다.

다음 4M에서는 각 부분주소가 다음글자 장부를 독립적으로 세고, 추론 때 세 장부의
정규화된 geometric product로 다음글자 확률을 만든다. 즉 full token 표 하나가 아니라
세 부분주소의 교집합이 예측을 만든다. 비한글 문맥은 모든 팔에 같은 unigram을 쓴다.

```text
p(y | x) = Normalize_y Product_r p(y | address_r(x))^(1/3)
```

## CPU 상한 팔

- `PACL`: train-only 예측관계에서 결정화한 19/21/28 hard product 주소.
- `SHUFFLE`: PACL tuple multiset을 빈도 8분위 안에서 100% 이동.
- `TOKEN`: 같은 19x21x28 공간의 무작위 고유 tuple.
- `CANONICAL`: 실제 초중종 주소.
- `FLAT68`: 같은 예측 signature를 68개 단일 주소로 학습한 비조립 대조.
- `UNIGRAM`, `EXACT_BIGRAM`: 절대 바닥과 대용량 token-ID 상한.

PACL/SHUFFLE/TOKEN/CANONICAL은 정확히 68개의 다음글자 장부와 동일 smoothing을 쓴다.
FLAT68도 68개 장부만 쓴다. 주소 귀납 6M, 장부 학습 4M, untouched validation 2M은
겹치지 않는다. 외부 pretrained model, weight, embedding, teacher는 없다.

## GPU 구현문

다음을 전부 통과할 때만 GLIM 시간상태 몸통을 만든다.

```text
min(SHUFFLE,TOKEN,CANONICAL,FLAT68) - PACL >= 0.15 full-character BPC
PACL <= 4.75 full-character BPC
PACL - EXACT_BIGRAM <= 0.25 BPC
Hangul-context validation mass >= 0.35
finite, unique-full-address, split/provenance, tuple-multiset, derangement audit PASS
```

실패하면 cluster 수, SVD 폭, smoothing, 축 순서, 결합온도를 조정하지 않는다. 이는
601의 hidden-vector VQ가 아니고, 618의 문맥 random projection도 아니다. 708은 **기호의
예측주소 자체를 hard product code로 귀납하고 그 부분주소 장부가 직접 확률을 계산**한다.

이 CPU 판은 Transformer 우위나 최종 언어모델 성능의 증거가 아니다. 대격차 상한을
통과할 경우에만 동일시간 GPU 몸통, 3시드, 데이터 4배 검증을 연다.
