# GLIM3-708 PACL 판정

## 결론

`KILL_PACL_CPU_GATE_FAIL`

train-only 전이분포로 19/21/28 hard 부분주소를 학습하고 full tuple을 유일하게 만든
새 주소계는 random·canonical·빈도대 shuffle보다 분명히 좋았다. 그러나 조립식
부분주소 자체가 평면 학습주소보다 나빴고 절대성능도 exact token bigram에 크게 졌다.

| 팔 | untouched 2M full-character BPC |
|---|---:|
| EXACT_BIGRAM | **4.931125** |
| FLAT68 | **5.891893** |
| PACL | 5.993718 |
| TOKEN | 6.148303 |
| CANONICAL | 6.177509 |
| SHUFFLE | 6.246972 |
| UNIGRAM | 6.879240 |

- PACL 소유신호: SHUFFLE/TOKEN/CANONICAL 대비 `+0.25325/+0.15459/+0.18379 BPC`.
- 조립성 반증: FLAT68이 PACL보다 `+0.10182 BPC` 우수.
- 절대 병목: PACL은 EXACT_BIGRAM보다 `1.06259 BPC` 나쁨.
- 한글 문맥 질량, 확률 정규화, finite, 68-row 동일예산, 1,804 unique tuple,
  빈도대 tuple-multiset derangement, split/provenance는 통과.

## 닫는 범위

정적 글자마다 예측분포로 학습한 고정 product code를 붙이고 부분주소 장부를 곱하는
계열은 대격차 몸통이 아니다. cluster 수, SVD 폭, smoothing, 축 순서, 결합온도를
조정하지 않는다. 다음 주소는 글자에 영구 부여되는 표찰이 아니라 문맥·관계·시간에
따라 생기는 사건상태여야 한다.

## 근거

- `GLIM3_708_PREDICTIVE_ADDRESS_CRYSTAL_LATTICE_AUDIT.py`
- `GLIM3_708_PACL_SMOKE.json`
- `GLIM3_708_PACL_AUDIT.json`
