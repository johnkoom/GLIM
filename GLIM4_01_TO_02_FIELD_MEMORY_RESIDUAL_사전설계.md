# GLIM field x exact-frame memory residual 사전설계

Field-conv 단독은 TRUE/TOKEN 소유격차 `+1.04182 BPC`를 만들었지만 exact bigram보다
`1.62120 BPC` 나빴다. 원인 경계는 구조 일반화는 있으나 exact successor 기억이 없다는 것.

- exact bigram은 token ID가 아니라 bijective GLIM64 frame equality로 해석한다.
- field checkpoint는 동결한다. 재학습·폭·깊이 변경 없음.
- 최종 logit: `log P_exact_frame_bigram + alpha * field_candidate_score`.
- alpha는 untouched train[100k:125k]에서 `[0,.125,.25,.5,.75,1]` 중 선택한다.
- test는 기존 untouched val[:25k].
- TRUE/TOKEN checkpoint 모두 같은 계약으로 평가한다.

gate: exact memory 대비 TRUE `>=0.25 BPC`, TOKEN 대비 TRUE `>=0.15 BPC`, paired CI 양수.
실패하면 field-conv 계열 전체를 닫는다.
