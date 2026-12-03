# GLIM4 동적 뇌 후보 근본감사

작성일: 2026-08-26  
판정: `NO_EXPERIMENT__NO_NEW_PREDICTIVE_STATE_INVARIANT`

## 결론

현재 증거로는 기존 계보와 다른 `GLIM 전용 동적 의미상태`가 없다. 새 이름을 붙여
자연실험을 여는 것은 금지한다.

## 왜 후보가 사라졌는가

과거를 다음 예측에 쓰는 계산은 저장 위치에 따라 셋뿐이다.

1. 고정 크기 상태에 압축한다: DFA, WFA, PSR, RNN, SSM, RWKV, xLSTM.
2. 현재 질의로 과거 사건을 다시 고른다: attention, pointer, cache, fast weight.
3. 관측 문맥을 주소별로 남긴다: n-gram, CTW, suffix graph, ledger, LCC.

GLIM 비트로 구현해도 정보의 보관 방식은 이 셋 중 하나다. 이번 감사에서 검토한 latch,
NFA, Boolean 회로, parity rule, associative memory는 각각 1~3으로 환원됐다.

## 이번에 닫힌 두 가설

### 정적 규칙 뇌

GRB는 100M LCC를 규칙으로 압축했지만 BPC가 `0.007045` 나빠졌고 canonical 소유권도
`-0.008455`였다. LPCO는 train-table posterior에 큰 예측정보가 있음을 확인했지만,
795개 mask/XOR/popcount 회로는 그 정보를 회수하지 못했다. TRUE 회수율은 `-14.62%`였다.

따라서 order64 장부의 힘은 `last64 비트 모양의 공통 공식`이 아니라, 실제로 관측된
문맥과 후속의 결합에 있다.

### 동적 GLIM 전용 상태

- CELC: 먼 과거 운반은 exact였지만 현재 문맥이 무엇을 읽을지 못 배웠다.
- DHBA: 상태가 단조 union으로 포화됐고 persistence 제거가 `0.065974 BPC` 더 좋았다.
- 214G: 합성 state birth는 성공했지만 자연 predictive state는 태어나지 않았다.
- 700/701: tensor recurrence 자체는 강했지만 TOKEN이 canonical GLIM보다 좋았다.
- 625~627: 연상기억은 먹혔지만 GLIM 주소 소유권은 재현되지 않았다.

즉 실패 원인은 비트 운반이나 모델 폭이 아니다. 자연 next-bit 오차만으로
`무엇을 쓸지-무엇을 읽을지-어느 둘을 묶을지`를 GLIM 구조가 특별히 더 작게 배우는
법칙이 발견되지 않은 것이다.

## 정보론적 경계

닫힌 어휘에서 복호 가능한 `phi(character)`와 character ID는 같은 정보를 가진다.
ID 기계는 고정 compiler로 `phi`를 만든 뒤 GLIM 기계를 그대로 실행할 수 있다.
그러므로 GLIM 부호만으로 일반 의미정보가 추가되거나, 모든 동예산 모델보다 우월해지는
정리는 성립하지 않는다.

GLIM이 실제로 소유할 수 있는 차이는 다음뿐이다.

- 부분구조 공유에 따른 표본효율
- 미관측 글자의 조립
- 합법 프로그램 실행비와 bit hardware 효율

현재 자연증거도 이 경계와 일치한다. GOPC는 open-world cold start를 통과했고, LCC는
40M 동일확률 checkpoint를 `737.2MB -> 309.8MB`로 exact 압축한 뒤 100M 재투자에서
`+0.119972 BPC`를 얻었다. 반면 closed-vocabulary 장거리 의미상태의 큰 GLIM 소유권은 없다.

## 올바른 뇌 구조

현 단계에서 정직한 구조는 두 층이다.

```text
일반 predictive brain
  = 장거리 의미, 선택, 기억

GLIM program/compiler
  = 합법 조립, 미관측 입력, 부분구조 공유, bit 실행 최적화
```

첫 층이 RWKV, xLSTM, attention 또는 새 일반 기억법이면 그 성능을 GLIM 발명으로 세지
않는다. 둘째 층이 같은 품질에서 비용을 줄이거나 open-world 일반화를 높인 몫만 GLIM
소유다.

## 재개 조건

다음 자연실험은 아래 중 하나가 생길 때만 연다.

1. TOKEN/SHUFFLE로 같은 크기에 모사되지 않는 새 GLIM 정보원.
2. 자연 train-only 자료에서 canonical GLIM predictive circuit가 크게 작다는 증명.
3. 실제 FPGA/ASIC/neuromorphic 비용으로 같은 품질을 대폭 싸게 만드는 실행 불변량.
4. 목표를 `GLIM 전용 의미뇌`가 아니라 `일반 뇌 + GLIM compiler` 결합으로 명시 변경.

그 전 GPU 실행은 새 지식을 만들지 않는다.

## 근거

- `GLIM4_GRB_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_LPCO_POST_ORACLE_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_01_CANONICAL_EVENT_LATCH_CIRCUIT_종합판정.md`
- `GLIM4_01_DHBA_COMPONENT_PAIR_전체실패사_종합판정_2026-08-26.md`
- `GLIM4_01_FIXED_STATE_WRITE_READ_CREDIT_NO_GO_2026-08-26.md`
- `GLIM3_700_KPS_FUSED_CUDA_판정.md`
- `GLIM3_701_TAPES_판정.md`
- `GLIM3_625_627_초고등수학_뇌인지_최종판정.md`
- `GLIM4_OPEN_WORLD_PROGRAM_CONSOLIDATOR_FINAL_SPEC_2026-08-26.md`
- `GLIM4_LCC_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
