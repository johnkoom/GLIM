# GLIM4-01 단일실험 규칙 및 3회 연속 막힘 감사

작성일: 2026-08-26  
판정: `BLOCKED__NO_NONDUPLICATE_CANDIDATE_UNDER_CURRENT_CONTRACT`

## 고정 연구 순서

```text
정확 가설 1개
-> 불변량·비중복·반증문 사전등록
-> 자연 실험 1개
-> GLIM 전체 실패사 종합검토
-> 다음 가설 1개
```

동시에 여러 후보를 돌리거나, 실패한 후보의 폭·문턱·상태 수만 바꿔 재실험하지 않는다.

## 직전 한 개 실험

DHBA component-pair는 exact packed invariant와 합법 출력 정규화, TRUE 소유권을
통과했지만 다음 핵심문을 모두 실패했다.

- TRUE-order64: `+3.331580 BPC`
- TRUE-full-character-bigram: `+3.460453 BPC`
- 장기 persistence 제거 효과: `-0.065974 BPC` — 장기상태가 오히려 해로움
- 원인: 상태가 `seen_t = seen_(t-1) OR components_t`인 포화 존재집합으로 퇴화

따라서 local joint와 long selection을 모두 실패했고 후보를 종료했다.

## 이후 세 번의 이론 재검토

1. 비단조 상태 감사: MTF/LRU, antichain NFA, sparse WFA/HMM/PSR, BDD 합성은 각각
   recency, corpus path ledger, weighted predictive state, suffix-ledger distillation로 환원됐다.
2. 목표 완료감사: prefix-conditioned joint, learned long selection, order64 quality,
   same-quality efficiency가 미달 또는 반증됐다.
3. 이번 재감사: CSSR/ALERGIA/MDI/right-congruence causal automaton도 검토했다. 이는
   일반적인 PDFA state-splitting/merging 계열이며, 저장된 214/219/618/predictive-quotient
   계보와 계산 종류가 같다. variable executable GLIM에 다시 구현하는 차이는 있으나,
   자연 full-LM `+0.10 BPC` 하한이나 TRUE에만 작은 quotient가 존재한다는 증거가 없다.

## 왜 새 실험을 열 수 없는가

고정 유한상태에서 과거를 쓰는 방법은 결국 다음 셋 중 하나다.

1. 사건을 주소로 저장 — ledger/window/cache/pointer
2. 과거를 가중 상태로 압축 — WFA/PSR/RNN/SSM/reservoir
3. 유한 symbolic state로 몫냄 — DFA/NFA/predictive automaton

현재 계약은 1과 dense 형태의 2를 배제했고, sparse/binary 2와 3은 이미 자연자료에서
GLIM 소유 하한·장기선택·절대품질 중 하나를 실패했다. 오른쪽 합동이나 causal state라는
이름을 붙여도 새 정보원은 생기지 않는다.

또한 복호 가능한 GLIM 부호는 닫힌 어휘에서 token 부호와 상호 고정회로 변환 가능하다.
따라서 GLIM 고유 대격차는 표현력 자체가 아니라 부분구조 공유, 미관측 조립, 실제 bit
hardware 비용 중 하나에서 나와야 한다. 현재 full-LM 자연 증거는 TRDG `0.07402 BPC`,
QOR `0.00487 BPC`, OOV 사건 이득은 크지만 적용질량이 부족해 보수 `0.10 BPC` 문을 못 넘는다.

## 재개 조건

다음 자연 실험은 아래 셋 중 적어도 하나가 새로 생길 때만 연다.

- 기존 계보와 다른 상태 불변량 및 그 구성적 증명
- TRUE canonical GLIM에만 작은 predictive circuit/quotient가 존재한다는 train-only 하한
- 동일품질에서 대규모 재투자가 가능한 실제 bit hardware 비용 증거

그 전의 코딩·GPU 실행은 연구 진척이 아니라 꽝 재발급이다.

## 근거

- `GLIM4_01_DHBA_ONE_EXPERIMENT_AUDIT.json`
- `GLIM4_01_DHBA_COMPONENT_PAIR_전체실패사_종합판정_2026-08-26.md`
- `GLIM4_01_POST_DHBA_NONMONOTONE_STATE_TRILEMMA_2026-08-26.md`
- `GLIM4_01_SUPER_ALGORITHM_GOAL_AUDIT_2026-08-26.md`
- `GLIM4_01_FIXED_STATE_THEORY_AUDIT_2026-08-26.md`
- `GLIM4_01_FIXED_STATE_GLIM_SEPARATION_NO_GO_2026-08-26.md`
- `GLIM3_219A_BIT_SERIAL_CAUSAL_QUOTIENT_RESULTS.json`
- `glim3_618_results.json`
- `GLIM4_01_PREDICTIVE_QUOTIENT_BIT_AUTOMATON_1M.json`

