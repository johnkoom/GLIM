# GLIM4-01C3 Boundary-Aligned Bit Law 사전설계

## 원인

1M raw-lag 숲은 lag 65~256 split을 496개 만들었지만 node-conditional causal shuffle에서
TRUE BPC 변화가 `-0.000261`, CI95 `[-0.000605,+0.000082]`였다. 반면 lag 1~64
shuffle은 `+0.113361` 악화했다. 단어 상태는 보존했지만 학습기는 근거리만 읽었다.

가변길이 GLIM codeword에서는 같은 이전 글자의 같은 구조 bit도 code 길이와 앞 글자 길이에
따라 절대 lag가 달라진다. 고정-lag tree는 이 법칙을 각각 다시 배워야 한다.

## 01 유지 계약

- 모델 상태는 그대로 문자 시작 직전 마지막 256 raw GLIM bit다.
- 현재 GLIM grammar node와 강제-bit 비용 0 계약도 그대로다.
- 새 embedding, token/context ID state, successor ledger, dense hidden은 없다.
- grammar가 이미 제공하는 문자 경계로 raw tape 주소만 `(char_back, bit_from_end)`에 맞춘다.
- padding은 content 0과 구별되도록 별도 valid bit로 표시한다.

따라서 모델 전체 교체가 아니라 같은 raw-tape 모델의 학습 주소계만 교체하므로 01에 남는다.

## 인과 게이트

- `char_back >= 4` feature block을 grammar node 안에서 셔플한다.
- target, grammar node, model, short feature는 고정한다.
- paired sequential-block CI95 하한이 0보다 커야 word-scale flow를 쓴 것으로 인정한다.
- `char_back <= 3` 셔플은 positive control이다.
- TRUE는 SHUFFLE과 기존 matched 100k raw-lag 숲도 함께 비교한다.

인접 depth/leaf 조정으로 통과시키지 않는다. 경계 정렬 자체가 효과가 없으면 이 주소계는 닫는다.
