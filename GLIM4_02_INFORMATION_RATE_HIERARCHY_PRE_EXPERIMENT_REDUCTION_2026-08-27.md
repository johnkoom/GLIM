# GLIM4-02 정보율 계층 후보 사전 환원 감사

작성일: 2026-08-27  
판정: `REJECT_AS_NEW_BRAIN__PARK_AS_GLIM_EXECUTION_ARCHITECTURE`

## 출발 문제

REPP는 비싼 상태 갱신을 `0.096224x`로 줄였지만, 오류 사이의 원문 경로를 버려
`+3.246224 BPC` 악화했다. 반대로 RAW는 경로를 보존하지만 모든 GLIM bit에서 비싼
상태를 갱신한다. 필요한 것은 관측을 버리지 않으면서 비싼 갱신만 줄이는 구조다.

## 검토 후보: GIRH

`GIRH = GLIM Information-Rate Hierarchy`

싼 local state는 모든 canonical GLIM `(grammar_state, bit)`를 순서대로 본다.

```text
u_(t+1) = Local(u_t, grammar_t, bit_t, g_i)
ell_t   = -log2 P_local(bit_t | u_t, grammar_t, g_i)
```

누적 정보량이 예산 `B`를 넘을 때만 patch를 닫는다. 경계는 관측된 과거만 사용하므로
생성 때도 causal하다.

```text
R_t = R_(t-1) + ell_t
boundary_t = legal_boundary_t AND (R_t >= B OR hard_reset_t)
m_i = Encode(all local transitions in patch i)
g_(i+1) = Global(g_i, m_i)
```

비싼 `Global`은 patch당 한 번만 실행한다. local decoder는 patch 안의 모든 bit를
`g_i`, local prefix, GLIM grammar에 조건부로 예측한다.

```text
P(bit_(t+1)) = Decode(g_i, u_t, grammar_(t+1))
P(character) = product of legal branch probabilities
```

따라서 모든 관측 bit에 next-bit loss가 있고, 합법 글자 전체 확률합은 정확히 1이다.

## 기존 실패를 고치는 지점

1. REPP와 달리 오류 사이 bit를 삭제하지 않는다. local trajectory가 patch message에 들어간다.
2. CEPS와 달리 choice마다 비싼 의미상태를 갱신하지 않는다. 여러 choice를 정보량 기준으로 묶는다.
3. PCBR/GAST와 달리 초중종·phase를 의미주소나 push/pop 표찰로 가정하지 않는다.
4. GLIM grammar의 forced transition은 local 실행만 하고 global 계산을 쓰지 않는다.

## 계보 환원

이 구조는 새 predictive-state 대수가 아니다.

- MegaByte: local model / patch / global model의 고정 다중척도 구조.
- BLT: next-byte entropy로 동적 patch를 만들고 local encoder, global Transformer,
  local decoder로 모든 byte를 예측한다.
- ByteFlow: latent coding rate로 경계를 학습한다.
- HM-RNN: 관측 흐름에서 latent boundary와 다중 시간척도 update를 학습한다.
- 로컬 `GLIM2 v24`: 58-bit 한 음절 patch.
- 로컬 `GLIM3_606`: 예측 margin 기반 dynamic GLIM-address patch sidecar.

GIRH의 식은 이 계열을 canonical GLIM grammar에 맞춘 것이다. REPP 수리는 되지만
RWKV/xLSTM/attention과 다른 새 관계기억 원리, 새 write/read algebra, 새 credit 원리를
만들지는 않는다. 이름을 새로 붙여 `글림 전용 의미뇌`라고 부르면 틀리다.

## GLIM이 실제로 소유할 수 있는 몫

GIRH를 나중에 공학 후보로 시험한다면 GLIM 소유권은 다음으로만 판정한다.

1. exact grammar의 forced path 때문에 같은 BPC에서 global update가 더 적다.
2. canonical 부분프로그램이 같은 길이·빈도의 SHUFFLE보다 local 계산이나 표본 수를 줄인다.
3. 미관측 한글도 같은 local compiler와 legal decoder로 처리한다.

global brain의 언어성능은 generic 몫이다.

## 현재 결정

현재 목표는 `기존 몸통보다 나은 새 GLIM 사고기관`이다. GIRH는 유망한 계산절약
아키텍처지만 그 목표의 새 뇌가 아니다. 따라서 코드·GPU·새 실험 번호를 열지 않는다.

목표를 `새 의미뇌`에서 `GLIM-native compute-scaled model`로 바꿀 때만 한 번의 봉인 판을
열 수 있다. 그 판은 RAW와 같은 모든-bit likelihood를 유지하면서 global update `<=0.20x`,
BPC 악화 `<=0.05`, 실제 처리량 `>=3x`, legal mass error `<=1e-10`을 동시에 요구해야 한다.

## 근거

- `GLIM4_02_REPP_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-27.md`
- `GLIM4_01_CEPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_02_GAST_NATURAL_SCOPE_POST_AUDIT_2026-08-27.md`
- `GLIM4_02_COMPILER_SIMULATION_BOUND_AND_GOAL_BLOCKER_2026-08-27.md`
- `GLIM3_606_GLIM_LATENT_PATCH_LOCAL.py`
- MegaByte: https://arxiv.org/abs/2305.07185
- HM-RNN: https://arxiv.org/abs/1609.01704
- BLT: https://arxiv.org/abs/2412.09871
- ByteFlow: https://openreview.net/forum?id=GhJIa921j7
