# GLIM4-P 연속 이론탐색 9차 — 가역 예측 매크로 재컴파일

작성일: 2026-08-29  
상태: `BLOCKED_REPEAT__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
```

## 후보

canonical GLIM bit program들을 lossless predictive macro로 묶고, macro invocation도 원래
literal circuit를 실행하게 하여 bit lineage를 보존한다. predictor는 macro의 shared
transition을 학습하고 GLIM-C가 최종 expansion과 legal output을 보장한다.

## 기존 자연판과 동일성

이 후보는 이미 다음 세 판에 포함된다.

1. `GLIM3_705 GRMC`: 10M train/2M heldout, arm마다 1,024 macro, span 4, lossless decode.
2. `GLIM3_690 WGPR`: 미관측 단어에서 train-seen GLIM program의 재사용 질량.
3. `GLIM4 predictive quotient`: 미래분포가 비슷한 history의 상태 macro.

## 직접 결과

```text
GRMC heldout BPC:
  TOKEN   4.096946
  TRUE    4.484532
  SHUFFLE 4.477842

TRUE는 TOKEN보다 -0.387586 BPC, SHUFFLE보다 -0.006690 BPC.
TRUE event-rate 0.947495는 TOKEN 0.821238보다 나쁨.

WGPR:
  full validation character 재사용 질량 TRUE 0.34715%
  TRUE-SHUFFLE 고유 질량 0.05050%p

Predictive quotient:
  local prefix 대비 -0.028605 BPC
  second state 추가 -0.003192 BPC
```

## 판정

가역성과 literal expansion은 성립한다. 실패한 것은 canonical GLIM macro가 자연 예측법을
TOKEN/SHUFFLE보다 더 압축한다는 핵심 가설이다. 매크로 수·span·PPM order·state 수를
조정하는 것은 같은 실패가설 반복이다.

```text
VERDICT = BLOCKED_REPEAT__PREDICTIVE_MACRO_ALREADY_FAILED_NATURAL_CONTROLS
```

다음 주기는 지금까지의 차단들을 동시가능성 정리로 묶고, 그 정리가 남기는 유일한 열린
가정이 무엇인지 정확히 분리한다.
