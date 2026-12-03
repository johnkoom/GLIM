# GLIM4-P 연속 이론탐색 17차 — corpus-adaptive code 환원

작성일: 2026-08-29  
상태: `CYCLE_17_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_17
```

## 문헌에서 확인한 새 사실

`Corpus-Dependent Subcharacter Encoding`은 문자 내부의 전통적 언어 구조를 고정해서 쓰는
대신 말뭉치 통계에 맞춰 원자 코드를 배정한다. 부록의 일본어·중국어 intrinsic 결과에서는
저자의 corpus-dependent code와 Random code가 character/byte보다 대체로 유리했고, 획 기반
부호는 나빴다. 이는 `언어학적으로 정당한 subcharacter code이면 예측에도 자동 유리하다`는
가정을 지지하지 않는다.

## 후보

canonical GLIM을 보존하면서 문맥마다 가역 bit permutation/code mode를 선택해 다음비트
조건부 엔트로피를 줄이는 `adaptive reversible GLIM code`를 가정한다.

## 6개 기구 감사

- State: 현재 code mode 또는 codebook index
- Write: 관측 GLIM code에 따라 mode 전이
- Compose: mode-conditioned finite-state transduction
- Read: mode별 다음 bit probability
- Credit: coding length / next-bit NLL
- LegalOutput: inverse transducer 뒤 GLIM-C 합법 출력

## 환원

1. code mode 수가 고정이면 HMM/FST 또는 switching finite-state predictor다.
2. codebook가 말뭉치와 함께 늘면 corpus code ledger다.
3. mode를 문맥의 일반 predictor가 고르면 그 predictor가 의미기관이고 recoding은 GLIM-C다.
4. canonical GLIM literal을 다른 corpus code로 치환하면 기본 GOAL의 직접 lineage가 사라진다.
5. 가역 recoding은 정보량을 추가하지 않으므로 별도 State/Write/Query 문제를 해결하지 않는다.

## 판정

`BLOCKED_REPEAT__ADAPTIVE_CODE_IS_FST_OR_COMPILER_NOT_PREDICTIVE_BRAIN`

남기는 증거: 좋은 부호의 이득은 언어학적 해석 가능성보다 corpus 통계 정렬에서 올 수 있다.
따라서 다음 후보는 canonical GLIM의 의미를 선언하지 말고, 실제 양성이었던 직접 bitflow와
삼항 출력결합이 새로운 동적 상태의 식별 비용을 줄이는 식을 보여야 한다.

## 근거

- https://aclanthology.org/2026.acl-long.1596.pdf
