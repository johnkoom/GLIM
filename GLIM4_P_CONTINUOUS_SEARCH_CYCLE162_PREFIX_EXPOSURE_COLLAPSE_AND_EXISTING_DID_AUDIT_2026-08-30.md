# GLIM4-P 연속탐색 Cycle 162 — prefix 노출 exact-match 붕괴·기존 DID 감사

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__EXACT_PREFIX_MATCH_COLLAPSES_TO_FREQUENCY_TIES__HISTORY_DID_ALREADY_NEGATIVE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU_EXPERIMENT = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE
```

## 활성 GOAL 카드

- 미해결 병목: raw GLIM proper-part가 자연 비국소 관계를 보존·선택 읽게 하는 새 State algebra와
  canonical ownership의 직접증거가 없다.
- 이번 질문: Cycle161의 token-weighted prefix exposure를 exact 보존하면서 90% 이상 token mass의
  character↔proper-part incidence를 바꾸는 SHUFFLE이 존재하는가?
- 직접 진전: 존재성 정리 또는, 불가능할 경우 이미 검증되지 않은 대체 식별식.
- 범위 잠금: control engineering을 새 예측 알고리즘으로 부르지 않고, 기존 history-shuffle을 재실행하지 않는다.

## exact prefix-exposure 붕괴 정리

canonical prefix tree의 leaf 집합을 `L`, 문자 `a`의 train occurrence 수를 `n(a)`, 문자에 leaf를 배정하는
compiler를 `sigma`라 하자. edge `e`의 token-weighted exposure는

```text
E_e(sigma) = sum_a n(a) * 1[e is on path to sigma(a)]
```

이다. TRUE와 control이 **모든 edge**에서 `E_e`를 exact 공유한다고 하자. 각 leaf `l`에는 그 leaf로만
들어가는 마지막 edge `e_l`이 하나 있으므로

```text
E_{e_l}(sigma) = n(sigma^{-1}(l)).
```

따라서 `E_{e_l}(sigma)=E_{e_l}(TRUE)`는 leaf `l`에 배정된 문자의 빈도가 원래 문자와 정확히 같음을
강제한다. 결론은 다음이다.

```text
모든 prefix/branch exposure exact match
  => 각 leaf의 token frequency exact match
  => nonidentity permutation은 동일 빈도 문자끼리만 가능
```

문자별 code length, choice/forced schedule, legal class까지 같이 맞추면 교환 가능 집합은
`동일 빈도 ∩ 동일 schedule ∩ 동일 legal stratum`으로 더 줄어든다. 90% token-mass intervention은
그 교환 가능 집합이 전체 token mass의 90% 이상일 때만 가능하다. 현재 권위 파일에는 이를 보인 증거가
없으므로 가능하다고 가정할 수 없다.

`V_s`는 choice state에서 `B_{s,0}+B_{s,1}`로 정해지므로 모든 branch edge exposure를 맞추면 별도 조건이
아니다. Cycle161의 exact 조건은 혼입 제거의 충분조건이지만, leaf까지 전부 적용하면 wide SHUFFLE을
빈도 동률 permutation으로 붕괴시키는 과제약임을 이번 정리가 확정한다.

## 단일 완전-matched SHUFFLE이 해결책이 아닌 이유

두 극단이 생긴다.

```text
prefix exposure를 exact match:
  frequency ties 밖의 canonical assignment를 바꿀 수 없어 intervention이 약해진다.

wide codeword permutation:
  90% 이상 assignment는 바꿀 수 있지만 prefix update 수·branch imbalance가 달라져
  local compiler/optimization 효과와 nonlocal relation 효과가 섞인다.
```

따라서 한 SHUFFLE에 `강한 개입`과 `모든 노출 exact match`를 동시에 요구하는 방식은 일반 해법이 아니다.
Cycle147의 word-type FORM margin 대조는 그 후보의 endpoint evidence에는 맞았지만, token-weighted online
prefix tree 전체로 확대하면 위 leaf 정리에 걸린다.

## 가능한 대체 식별식과 중복 감사

대안은 compiler별 노출량을 억지로 같게 만들지 않고, **각 compiler 안에서 동일 노출을 유지한 채 먼
history만 파괴**한 뒤 그 효과의 차이를 보는 것이다.

```text
G_c = L(c, far-history-shuffled) - L(c, real-history)
I_GLIM = G_TRUE - G_SHUFFLE
```

같은 `c` 안의 두 항은 compiler, target, grammar node, update/exposure를 공유한다. `I_GLIM>0`이면 canonical
compiler에서만 먼 history가 더 유용했다는 interaction이다.

그러나 이 식별식은 새 제안이 아니다. 다음 권위 결과가 이미 정확히 실행했다.

- 결과: `GLIM4_01_WORD_FLOW_CAUSAL_ABLATION_1M.json`
- source: `GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_SCALE_1M.json`
- 평가: 각 arm 60,000 choice events, long lag `65..256`
- 개입: grammar node 안에서 history block만 permutation, target/order/model 고정

실측은 다음과 같다.

```text
TRUE long-history shuffle delta:
  -0.000261442 choice-bit BPC
  CI95 [-0.000604670, +0.000081785]

SHUFFLE long-history shuffle delta:
  +0.000252325 choice-bit BPC
  CI95 [-0.000004545, +0.000509196]

I_GLIM = TRUE - SHUFFLE:
  -0.000513767 choice-bit BPC
```

TRUE에서 long history를 섞어도 손실이 늘지 않았고 interaction은 음수였다. short/all-history shuffle은
양성 positive control이었지만 이는 주로 국소 raw-bit 연속성의 존재를 확인한 것이며, 자연 nonlocal
GLIM relation ownership을 열지 않는다.

기존 SHUFFLE은 8개 frequency bin 안에서 codeword를 전부 이동시켰고 codeword-length pair multiset은
보존했지만 exact prefix exposure는 맞추지 않았다. 따라서 absolute TRUE-SHUFFLE BPC에는 Cycle161의
혼입 경계가 남는다. 반면 **within-arm long-history ablation**은 같은 compiler 안에서 비교하므로 그
혼입으로 long-history 양성을 만들어낼 수 없고, 결과는 이미 음성이다.

## 실패사 환원

| 경로 | 가장 가까운 권위 증거 | 판정 |
|---|---|---|
| 모든 prefix exposure exact SHUFFLE | 이번 leaf-edge 정리 | 동일 빈도 permutation으로 붕괴 |
| wide frequency-binned codeword SHUFFLE | GLIM3-713 / GLIM4-01 forest | exposure confound가 남음 |
| compiler별 far-history DID | GLIM4-01 1M causal ablation | 이미 실행, interaction 음수 |
| short/all history 양성 확대 | F12·Cycle73 | local/equality 증거를 nonlocal 의미로 확대 불가 |

따라서 exact control의 조합만 바꿔 같은 raw-lag forest를 다시 돌리면 `BLOCKED_REPEAT`다.

## 여섯 메커니즘·근본·형식·공학 판정

```text
State:
  기존 forest는 last-256 raw bits와 grammar-node별 decision tree. 새 상태 불변량 없음.

Write:
  lag split/count calibration이며 address-value 동적 binding이 아님.

Compose:
  raw last-256 suffix 외 독립 chunk 합성식이 없음.

Read:
  fixed lag Boolean split. 현재 query가 특정 과거 relation을 고르지 않음.

Credit:
  count/gain fit은 causal하지만 long-history canonical interaction이 음수.

LegalOutput:
  GLIM grammar projection은 가능하나 새 relation law가 아님.

근본 구조:
  legal prefix와 raw bit는 실제로 남지만 이번 양성은 short/local에 한정.

형식:
  leaf-edge exposure 정리는 exact. 새 bounded Compose/Read는 없음.

공학:
  새 알고리즘이 없으므로 CPU/GPU 이식·효율 주장은 열리지 않음.
```

## 판정과 다음 비동형 조건

```text
맞음:
  모든 prefix exposure exact match는 각 leaf의 token frequency까지 고정한다.
  compiler별 far-history interaction은 노출 혼입을 피하는 유효한 인과절제다.

틀림:
  exact exposure와 90% wide intervention을 일반적으로 한 permutation에서 동시에 얻을 수 있다는 가정.
  history DID가 아직 안 해본 대안이라는 주장.

미확인:
  새 State algebra가 canonical proper-part로 5% 이상 자연 nonlocal 질량을 만드는지.

판정:
  NO_NEW_HYPOTHESIS__EXACT_PREFIX_MATCH_COLLAPSES_TO_FREQUENCY_TIES__HISTORY_DID_ALREADY_NEGATIVE
```

다음 이론 감사는 control 조합이 아니라, 기존 fixed-lag/equality/table/vector/matrix와 비동형인
`관측으로 생기는 relation address + 내용 분리 + query 선택 + bounded Compose` 연산을 1차 문헌이나
수학적 구성에서 찾아야 한다. 그 연산이 먼저 두-history 구별 반례를 통과하고, 그 뒤에만
TRUE/SHUFFLE/TOKEN 식별 설계를 붙인다. code·CPU·GPU는 계속 닫는다.

## 권위 해시

```text
GLIM4_01_WORD_FLOW_CAUSAL_ABLATION_1M.json
  CFB10474D5E572F31ACCB18A9FAA6523FDF6E0917EF9C24953EC4C8E9018CA30
GLIM4_01_WORD_FLOW_CAUSAL_ABLATION.py
  15BBEFAEC254BEEE0605D79BD734D51E15A8F0D8575C9E9508E8414C04CAD580
GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_SCALE_1M.json
  01ABBB104730D4E8F85F9A2FBDD968BD3A7DC9DD65636B4FC117621EDC648F77
```
