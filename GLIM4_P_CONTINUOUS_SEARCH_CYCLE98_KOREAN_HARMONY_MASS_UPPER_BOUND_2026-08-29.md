# GLIM4-P 연속 이론탐색 98차 — 한국어 모음조화 자연질량 상한

작성일: 2026-08-29  
상태: `KOREAN_HARMONY_SUPPORT_UPPER_BOUND_2_705_PERCENT__TSL_NATURAL_GATE_CLOSED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 권위 자연자료

Jo(2024)는 형태주석된 세종 구어 corpus `805,652` word token에서, stem 뒤에 모음조화 대상
V-initial suffix가 오는 token `21,796`개를 추출했다.

```text
all target harmony tokens = 21,796
all spoken word tokens    = 805,652
optimistic word-token mass
  = 21,796 / 805,652
  = 0.02705386...
  = 2.7054%
```

그중 `13,503` token은 마지막 stem vowel이 [ATR]이고 6개를 제외하면 harmonic form이었다.
나머지 `/a/, /o/` stem `8,293` token은 예외와 variation의 대상이다.

## 왜 이것이 낙관 상한인가

`2.7054%`는 다음 비용을 모두 무시한 최대치다.

```text
모든 target word에서 정확히 한 번 완전한 예측이득 발생
형태소 경계와 suffix type을 공짜로 앎
local baseline이 이미 아는 정보 0
예외와 variation 0
GLIM legal-choice event 수로 분모를 늘리지 않음
```

실제 raw GLIM next-choice 적용질량은 word-token 비율보다 작다. 따라서 TSL/ITSL이 한국어
모음조화만 소유할 경우 train-only 자연 적용질량 `>=5%`를 넘을 수 없다.

추가로 nonce stem의 harmonic 응답은 `32.0%`, real stem은 `76.7%`였다. 이는 규칙이 canonical
vowel feature 하나로 완전히 생산되는 것이 아니라 lexical identity와 예외에 크게 의존함을
보여준다. 그 부분을 정확히 맞추면 다시 lexical ledger가 필요하다.

## GLIM 근본 대조

```text
맞음:
  stem vowel proper-part -> suffix vowel choice는 GLIM이 직접 표현 가능한 natural law다.

틀림:
  이 법칙의 corpus 질량이 일반 GLIM-P를 지탱할 만큼 크다.

미확인:
  target 내부의 작은 이득조차 matched SHUFFLE/TOKEN보다 0.03 BPC 크다.
```

GLIM proper-part necessity는 있지만 `nonlocal + >=5% mass + matched ownership` 교집합은
닫힌다. 이것은 Cycle86의 정성판정을 실제 corpus 상한으로 강화한다.

## 여섯 메커니즘 영향

TSLIA feature module의 State/Write/Compose/Read/Credit/LegalOutput는 형식상 정의 가능하다.
그러나 자연 사전관문이 먼저 실패하므로 구현 적격성이 없다. k, tier, ITSL context, 확률 smoothing,
예외 table을 조정하는 것은 상한을 바꾸지 못한다.

## 최종 판정

`BLOCKED_NATURAL_MASS__KOREAN_VOWEL_HARMONY_MAX_WORD_TOKEN_SUPPORT_2_7054_PERCENT`.

코드·학습·GPU는 열지 않는다. TSL/ITSL과 한국어 모음조화는 일반 GLIM-P 경로에서 봉인하고,
다음 탐색은 GLIM proper-part가 필요하면서도 5% 이상의 자연 비국소 관계를 가진 별도 현상이나
전혀 다른 상태원리만 본다.

## 외부 근거

- Jo, `Korean vowel harmony has weak phonotactic support and has limited productivity`, 2024:
  https://doi.org/10.1017/S0952675724000071

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE86_NATURAL_CERTIFICATE_OWNERSHIP_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE93_TIER_SKIP_SUBREGULAR_STATE_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE97_TSL_FINITE_QUOTIENT_CORRECTION_2026-08-29.md`
