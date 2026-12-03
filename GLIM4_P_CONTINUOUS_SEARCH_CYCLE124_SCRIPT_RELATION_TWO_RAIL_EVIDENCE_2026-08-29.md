# GLIM4-P 연속탐색 Cycle 124 — 문자 rail·관계 rail 분리의 외부 인과증거

작성일: 2026-08-29  
판정: `NEW_DIRECTION_EVIDENCE__TWO_RAIL_SEPARATION_REQUIRED__NO_RELATION_MECHANISM_YET`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_124
```

## 새 문헌 사실

ACL 2026의 *Multilingual Language Models Encode Script Over Linguistic Structure*는 여러
다국어 LM 내부를 romanization, word-order shuffle, probe, causal intervention으로 분석했다.

- language-associated unit은 orthography/script에 강하게 묶였다.
- typological structure는 깊은 층에서 더 잘 복호화됐다.
- 생성은 typology probe 점수가 큰 단위보다 surface perturbation에 불변인 단위의 인과제거에
  더 민감했다.
- 주 분석은 Llama-3.2-1B와 Gemma-2-2B이며 더 큰 두 모델에서 핵심 현상을 확인했다.

근거: https://aclanthology.org/2026.acl-long.1554/

이는 Transformer 내부 관측이며 모든 알고리즘의 필연성을 증명하지는 않는다. 그러나
`표면 code와 일반 관계추상화가 같은 상태 하나여야 한다`는 가정을 지지하지 않는다.

## GLIM에 대한 최소 추론

```text
GLIM form rail:
  raw C/J/T literal, phase, provenance, legal execution, exact output assembly

relation rail:
  표면변형에 불변인 predictive relation state

certified port:
  relation Write/Read가 어느 raw GLIM occurrence와 legal choice를 사용했는지 증명
```

GLIM 비트를 초기에 vector로 바꾸고 버리는 단일 rail은 여전히 금지된다. 반대로 relation rail의
모든 상태까지 canonical 자모와 같은 좌표여야 한다고 강제하면, orthography와 abstraction의
역할분리를 막는다. `GLIM-C / GLIM-P 분리` 자체는 이 증거와 맞는다.

## 여섯 메커니즘 감사

```text
State:
  form rail은 정의 가능. relation rail의 새 물리상태는 문헌이 제공하지 않음.

Write(address,value):
  두 rail 사이 certified address가 필요하나 raw next-loss의 address birth는 미해결.

Compose(S_A,S_B):
  GLIM-C legal composition은 가능. relation state compact Compose는 미해결.

Read(query,state):
  current legal query와 invariant relation의 선택 port가 필요하나 미해결.

Credit:
  next-choice loss와 causal rail ablation으로 귀속 가능하나 잃은 binding을 만들지는 못함.

LegalOutput:
  GLIM-C가 정확히 담당 가능.
```

## 기존 계보와 차이·중복

- GLIM3-701 TAPES는 raw C/J/T를 매 층 넣었지만 하나의 learned state로 다시 합쳤고
  TRUE가 TOKEN/SHUFFLE보다 나빴다. `named wire 존재`만으로는 부족하다.
- RAPI는 paired encoder/decoder와 proof certificate를 요구해 certified port에 가깝지만,
  자연 address/query birth가 미해결이었다.
- Cycle112의 선택지 A인 `GLIM-C 보존 + generic GLIM-P 의미상태 허용`을 지지하는 외부
  인과증거는 늘었지만, current GOAL이 그 선택을 승인한 것은 아니다.

따라서 새 알고리즘 후보가 아니라 **올바른 분해조건의 강화**다.

## 근본·형식·공학 카드

```text
근본:
  GLIM 고유분은 form rail과 certified port에 남아야 하며 초기에 소실되면 안 된다.

형식:
  relation rail은 surface-invariant여야 하지만 State/Write/Read의 물리식이 별도로 필요하다.

공학:
  두 rail은 GLIM-C를 cheap exact path로 두고 relation memory 비용을 독립 측정하게 한다.

언어학:
  문자체계·형태음운 정보와 일반 통사·의미 추상화를 동일시하지 않는다.
```

## 판정

```text
맞음:
  GLIM-C / GLIM-P 분리는 현재보다 더 강하게 유지해야 한다.
  raw GLIM provenance가 끝까지 남는 별도 rail은 목표와 양립한다.

틀림:
  최신 문헌이 무벡터 relation rail 또는 새 memory algebra를 제공했다.
  script-conditioned unit 자체가 일반 semantic state라는 결론.

미확인:
  generic이지만 비벡터인 relation rail을 허용하면 GLIM 전체 알고리즘으로 인정할지.

현재 판정:
  NO READY candidate. 코드·학습·GPU를 열지 않는다.
```

`ACTIVE_SEARCH_CONTINUES`.
