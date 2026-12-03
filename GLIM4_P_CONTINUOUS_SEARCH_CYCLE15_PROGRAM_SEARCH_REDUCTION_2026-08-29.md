# GLIM4-P 연속 이론탐색 15차 — predictor program search 환원

작성일: 2026-08-29  
상태: `PROGRAM_SEARCH_HAS_NO_NATURAL_SPEC_OR_GLIM_SHORTNESS__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_15
```

## 문헌의 양성 범위

integer-sequence program synthesis는 기본 연산자와 self-learning tree search로 OEIS의
27,987개 sequence program을 발견했다. discrete search가 실제 법칙이 짧고 정답 실행으로
즉시 검증되는 영역에서는 작동한다는 증거다.

근거: https://ojs.aaai.org/index.php/AAAI/article/view/25930

## GLIM 적용 종이식

```text
State:       raw GLIM tape + bounded predictor program p.
Write:       p의 명령이 tape/register를 갱신.
Compose:     program concatenation/closure.
Read:        p가 legal next branch probability를 출력.
Credit:      heldout NLL + description length로 program search.
LegalOutput: GLIM-C grammar.
```

## 환원과 직접 장애

1. 자연언어에는 OEIS처럼 한 짧은 결정 프로그램을 판정하는 실행 specification이 없다.
2. NLL만으로 여러 program을 평가·생존시키면 Bayesian/MDL expert ecology다.
3. program이 raw context마다 case를 추가하면 CTW/PPM/grammar ledger다.
4. program이 tape의 과거 위치를 찾으면 pointer이고, fixed registers만 쓰면 finite automaton이다.
5. search policy를 neural model로 두면 그 model이 실제 predictor가 된다.
6. canonical GLIM에서 predictor program이 TOKEN/SHUFFLE보다 짧다는 자연증거도 없다.

판정: `BLOCKED_REPEAT__PROGRAM_SYNTAX_DOES_NOT_SUPPLY_PREDICTIVE_LAW`.

program synthesis의 성공 원인은 `짧은 ground-truth law + executable exact reward`였다. 현재
GLIM 자연예측에는 둘 다 확인되지 않았으므로 이를 성공가설로 옮길 수 없다.

