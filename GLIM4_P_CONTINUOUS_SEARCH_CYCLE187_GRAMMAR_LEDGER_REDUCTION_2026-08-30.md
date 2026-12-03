# GLIM4-P 연속탐색 Cycle 187 — 반복 문법 장부 환원

날짜: 2026-08-30  
판정: `BLOCKED_REPEAT__REPAIR_SEQUITUR_REDUCE_TO_FAILED_MACRO_OR_GROWING_GRAMMAR_LEDGER`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU/GPU = NOT_RUN
```

## 감사한 결합안

글림비트열에서 반복 구간을 Re-Pair·Sequitur류 비단말로 치환하고, 학습기는 비단말 전이를
예측하며 장부는 같은 규칙을 공유해 줄이는 안을 감사했다.

```text
State       = 현재 문법 stack 또는 최근 비단말 문맥
Write       = 반복 phrase를 새 production으로 등록
Compose     = production의 재귀적 literal GLIM-bit 전개
Read        = 현재 문맥에 맞는 production/follower 조회
Credit      = heldout prequential BPC와 event/state 절약
LegalOutput = production을 원래 GLIM bit program으로 exact 전개
```

## 기존 실패와의 정확한 환원

고정 train 문법이면 production은 lossless predictive macro다. 이 경우 `GLIM3-705 GRMC`가
이미 10M train/2M heldout에서 exact decode와 같은 예산을 검증했다. TRUE는 TOKEN보다
`0.387586 BPC`, SHUFFLE보다 `0.006690 BPC` 나빴고 사건 수도 TOKEN의 `1.15374x`였다.

문법을 문맥별로 계속 늘리면 State/Write/Read는 corpus-growing grammar ledger다. 이는
Cycle44 adaptor-grammar cache와 Cycle66 compressor-query reduction에 포함된다. 규칙의
빈도·길이·계층을 바꾸는 것은 macro budget/span/PPM order 조정이며 새 불변량이 아니다.

따라서 Re-Pair·Sequitur의 압축 성공만으로는 글림 소유 예측 이득이 생기지 않는다. TOKEN과
SHUFFLE보다 TRUE에서 동일 규칙이 더 자주 재사용된다는 새 train-only 증거가 없는 상태에서
코드나 스케일 실험을 열지 않는다.

## 다음 후보의 필수 차이

다음 결합 구조는 단순 반복 phrase가 아니라 하나의 canonical bit law가 동시에 다음 둘을
만족해야 한다.

1. heldout residual entropy를 matched TOKEN/SHUFFLE보다 최소 `0.03 BPC` 더 낮춘다.
2. exact ledger의 독립 count 또는 address 자유도를 matched controls보다 더 줄인다.

둘 중 하나만 만족하면 각각 기존 예측 매크로 또는 generic TCL 저장공학으로 분류한다.

## 근거

- `GLIM3_705_GRMC_사전설계.md`
- `GLIM3_705_GRMC_판정.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE9_PREDICTIVE_MACRO_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE44_ADAPTOR_GRAMMAR_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE66_COMPRESSION_DISTANCE_QUERY_REDUCTION_2026-08-29.md`
- `GLIM3_715_TUSCAM_제안서.md`
