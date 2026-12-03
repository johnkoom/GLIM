# GLIM3-712 GFBM 판정

## 결론

`KILL_GFBM_1M_GATE_FAIL`

| 팔 | 1M train / untouched 200K BPC |
|---|---:|
| TOKEN_BIGRAM | **4.872297** |
| TOKEN frame permutation | **7.059199** |
| TRUE GLIM64 | 7.259083 |
| frequency SHUFFLE | 7.336730 |

- TRUE는 빈도대 SHUFFLE보다 `+0.07765 BPC` 좋았지만 등록선 `+0.15` 미달.
- TOKEN codeword 재배열이 TRUE보다 `+0.19988 BPC` 좋았다.
- TRUE는 token bigram보다 `2.38679 BPC` 나빴다.
- 2만-char smoke의 `+0.72~0.78` 소유신호는 1M에서 사라진 저데이터 착시였다.
- 가역·unique frame, exact codeword multiset, hash drop 0, finite는 통과.

## 닫는 범위

저장용 fixed `1|GLIM58|00000` frame을 raw order-64 bit Markov stream으로 쓰는 방식은
언어모델 몸통이 아니다. hash 크기, min-count, bit order, fixed padding을 조정하지 않는다.

713은 이 저장 frame의 변형이 아니라 실제 초중종 길이와 payload만 실행하는 가변
명령 stream을 별도 원리로 한 번 판정한다. 거기서도 canonical이 동일 codeword 재배열을
이기지 못하면 raw GLIM bitstream 전체를 닫는다.

## 근거

- `GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT.py`
- `GLIM3_712_GFBM_SMOKE.json`
- `GLIM3_712_GFBM_1M_AUDIT.json`
