# GLIM4-P 연속탐색 Cycle 241 — 유량보존의 학습기 한계

작성일: 2026-08-30  
판정: `EXACT_LEDGER_COMPRESSION_ONLY__FLOW_CONSERVATION_ADDS_NO_NEW_NEXT_BIT_SUFFICIENT_STATISTIC`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문

Cycle240의 incoming/outgoing flow 관계를 단순 저장압축이 아니라 희귀 문맥의 next-bit 학습법으로 쓸 수 있는가?

## likelihood 분해

order-64 Markov predictor의 한 training stream likelihood는 시작경계를 제외하면

```text
P(stream | theta)
  = P(initial context)
    * product_v theta_v(0)^n(v,0) * theta_v(1)^n(v,1)
```

이다. 현재 context `v`의 next-bit parameter `theta_v`에 대한 충분통계는 이미 outgoing pair
`(n(v,0), n(v,1))`다. incoming count는 `v`가 몇 번 방문되었는지를 다시 세며,

```text
incoming(v) = outgoing(v) + boundary(v)
```

이므로 별도의 관측증거가 아니다.

cyclic wrap이면 empirical transition `P(b|v)=n(v,b)/sum_b n(v,b)`와 empirical state mass는
stationarity를 정확히 만족한다. 일반 segment도 시작·끝 `O(D/N)` 경계만 다르다. 따라서 flow constraint로
MLE나 KT row posterior를 다시 맞춰도 새 predictive information은 생기지 않는다.

## 가능한 변형의 환원

| 변형 | 실제 효과 | 판정 |
|---|---|---|
| tree edge count를 chord/boundary에서 복원 | 같은 sufficient statistic 무손실 복호화 | U-FCEL 장부 |
| incoming count를 pseudo-count로 한 번 더 더함 | 같은 방문을 중복 계수 | 잘못된 과신 |
| stationary prior로 여러 row 결합 | generic Markov regularization | GLIM 고유법칙 아님 |
| unseen edge에 max-entropy flow 할당 | 선택 법칙 없는 cycle 자유도 분배 | prior/평활화 |
| legal GLIM terminal로 projection | 합법 출력 보장 | GLIM-C, 새 relation learner 아님 |

## 여섯 메커니즘

```text
State:       de Bruijn support + edge counts
Write:       observed transition count 증가
Compose:     chunk count 합 + boundary 보정
Read:        같은 (n0,n1)의 KT posterior
Credit:      동일 next-bit log loss
LegalOutput: GLIM-C projection
```

Cycle240은 State의 저장좌표를 줄이지만 Write/Read/Credit의 통계내용은 바꾸지 않는다.

## 근본·형식·공학 판정

```text
맞음:
  flow law는 GLIM bitstream의 overlap 장부를 exact 압축할 수 있다.

틀림:
  incoming evidence가 outgoing next-bit count와 독립인 추가 학습신호다.
  유량보존을 loss에 넣으면 LCC보다 강한 learner가 된다.

미확인:
  GLIM의 합법 부분조립이 여러 context의 서로 다른 next law를 실제로 공유하게 하는 새 충분통계.
```

따라서 `U-FCEL = ledger algorithm`만 보존한다. 학습 알고리즘은 flow가 아니라 **controls보다 짧게
여러 context의 next law를 공유하는 GLIM 고유 sufficient statistic**을 찾아야 한다.

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE235_FLOW_CONSERVED_LEDGER_CANDIDATE_2026-08-30.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE240_FULL_SUPPORT_FLOW_LEDGER_REFINEMENT_2026-08-30.md`
- `GLIM4_A_SDTL_FINAL_ALGORITHM_SPEC_2026-08-30.md`
