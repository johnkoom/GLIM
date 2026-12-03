# GLIM4-P 연속탐색 Cycle 184 — 학습기·장부 역할공간 감사

날짜: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__LEARNER_LEDGER_ROLE_SPACE_REDUCES_TO_SEALED_OR_VECTOR_DEPENDENT_FAMILIES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
```

## SLL이 새로 준 증거

- exact LCC TRUE는 8,192 test 위치에서 SHUFFLE/TOKEN보다
  `+0.139975/+0.120043 BPC` 좋았다.
- 1.89MB C/J/T 구조학습기는 exact 장부보다 `+1.024802 BPC` 나빴다.
- TRUE의 miss/support 전 구간에서 Bayesian evidence가 LCC weight `1.0`을 골랐다.

즉 장부에 GLIM 고유 예측정보가 실제로 있으나, 얕은 형식법칙은 그 정보를 보완하거나
대체하지 못했다.

## 학습기가 장부에 할 수 있는 역할

| 역할 | 필요한 연산 | 기존 경계 |
|---|---|---|
| 주소 생성 | current context -> memory key | learned address 439~452, HBR, learned index |
| 값 압축 | key -> ledger posterior/residual | GRB/LPCO static rule·forest·parity 실패 |
| 쓰기/읽기 선택 | context -> unknown/known gate | target 전 unknownness classifier가 다시 주소/값 예측기 |
| 출력 혼합 | ledger probability + rule probability | SLL synergy 0, GLIM55B/C hidden feedback 실패 |
| consolidation/replay | episode -> shared generator + residual | Cycle168; generator가 Transformer/VAE vector에 의존 |
| 퇴출·외장관리 | cache/filter/SSD routing | 품질함수 불변인 deployment engineering |

## 최신 문헌 환원

- ICLR 2026 `Semi-Parametric Language Model with Selective Memory`는 pretrained LLM이 모르는
  atomic fact를 외부에 저장하고 retrieval 필요성을 계속학습한다. atomic fact 추출과 knownness,
  query가 vector Transformer에 공급된다.
- ICLR 2026 `MLP Memory`는 retrieval pattern을 작은 MLP parameter로 내재화한다. 장부를 줄이는
  원리는 유효하지만 압축기가 dense vector MLP다.
- ACL 2025 R3Mem은 virtual memory token과 reversible Transformer로 압축·복원한다.
- DynamicKV/selective cache는 attention score와 KV vector를 고른다.
- TPN context-sensitive memory도 local/global dense representation의 modulation이다.

모두 `강한 parametric learner + residual external memory`의 양성이다. 그러나 강한 learner를
제거하면 선택 기준이 사라지고, GLIM proper-part만 넣으면 SLL/GRB/LPCO 계열로 돌아간다.

## 수학적 경계

임의 다음값 장부 `D={(k_i,v_i)}`에서 학습기 `F`가 항목을 없애려면 각 제거항목에 대해
`v_i`를 허용오차 안에서 재생성해야 한다. 가능한 비용 위치는 셋뿐이다.

```text
shared parameters of F
remaining exception entries
external query/schema side information
```

세 비용을 모두 세면 `작은 learner + 작은 ledger`는 실제 key/value에 공유 생성법칙이 있을 때만
가능하다. 현재 자연자료에서 확인된 GLIM 공유법칙은 합법 조립과 국소 C/J/T이며, SLL은 이것이
exact suffix posterior의 대체법칙이 아님을 직접 보였다.

## 다음 비동형 조건

다음 실행 후보는 아래 중 하나를 train-only 자연자료에서 먼저 보여야 한다.

1. GLIM proper-part가 exact ledger residual의 conditional entropy를 matched TOKEN/SHUFFLE보다
   `>=0.03 BPC` 낮추는 새 shared law.
2. target·외부 schema 없이 current raw prefix에서 memory write와 later query를 같은 주소로
   보내는 새 observable invariant.
3. dense/vector hidden 없이도 state 수가 corpus row 수보다 sublinear이고 transition closure를
   만족하는 구성적 state-birth 법칙.

이 셋이 없으면 learner 폭·lag·rule·bin·prior·cache 비율을 바꾸는 코드는 금지한다.

## 근거

- `GLIM4_B_SLL_1M_VERDICT_2026-08-30.md`
- `GLIM4_GRB_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_LPCO_POST_ORACLE_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE168_CONSOLIDATION_REPLAY_VS_GENERATIVE_LAW_BIRTH_AUDIT_2026-08-30.md`
- https://openreview.net/pdf?id=5a2H3HEN61
- https://openreview.net/pdf/50bd80c1f691b81732c3e997e9d5ad9721738901.pdf
- https://aclanthology.org/2025.findings-acl.235/

