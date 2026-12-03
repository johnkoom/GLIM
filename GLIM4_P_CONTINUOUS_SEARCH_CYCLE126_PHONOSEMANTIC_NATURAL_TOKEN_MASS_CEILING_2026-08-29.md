# GLIM4-P 연속탐색 Cycle 126 — 음상징 자연 token 질량 상한

작성일: 2026-08-29  
판정: `PHONOSEMANTIC_GENERAL_LM_GATE_CLOSED__DOMAIN_MAX_6P1_TEXT_USABLE_MASS_LOWER`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_126
```

## 질문

Cycle125가 넓힌 `고유어 동사·형용사의 모음-의미 정렬 가능성`이 일반 예측기관의 자연
적용질량 `>=5%`를 만족할 수 있는가를 실제 token ratio 자료로 확인한다.

## 직접 자연자료

Jo & Ko(2018)는 36쌍의 한국어 모자 자연 상호작용 발화를 전사하고, 전체 word token 중
ideophone, expressive lengthening, word play의 비율을 연령집단별로 계산했다.

```text
preverbal child-directed speech   mean ratio = 0.061
early-speech child-directed       mean ratio = 0.045
multiword child-directed          mean ratio = 0.020
```

아이의 언어발달이 진행될수록 sound-symbolic word 비율이 줄었다. 논문은 초기 raw count로
word-play가 동반된 ideophone `2,958 token`, expressive lengthening `1,297 token`도 보고한다.

근거: https://talkbank.org/childes/access/EastAsian/0docs/jo2018.pdf

## GLIM text predictor에 대한 보수적 환원

보고된 `6.1%`는 GLIM이 전부 쓸 수 있는 질량이 아니다.

1. 세 범주 합계이며 서로 겹친다.
2. expressive lengthening과 word play의 핵심 신호는 pitch·duration·playful prosody라
   일반 정규철자 GLIM bitstream에 없다.
3. 6.1%는 preverbal infant-directed speech라는 특수영역이다.
4. 더 복잡한 multiword 단계의 합계는 2.0%다.
5. 각 token의 자모가 먼 문맥 relation의 address/query를 정한다는 검사는 없다.

따라서 text-only canonical vowel/consonant law가 쓸 수 있는 질량은 위 합계보다 작으며,
일반 성인 말뭉치의 `>=5%`를 지지하지 않는다. 성인 일반어에서 반드시 2% 이하라는 직접
측정은 아니므로 그 강한 수치는 주장하지 않는다.

## 여섯 메커니즘 관문

```text
State:
  음상 semantic class 또는 rewrite law는 일부 lexical prior만 보존.

Write(address,value):
  sound-symbolic word 내부 proper-part와 의미축의 결합은 가능하지만,
  의미축 자체는 사전·인간판정·멀티모달 장면 없이 raw text에서 미식별.

Compose(S_A,S_B):
  모음/자음 alternation과 reduplication 조립은 가능하나 문장 relation 조립은 없음.

Read(query,state):
  현재 word의 음상 prior는 읽을 수 있으나 필요한 먼 occurrence를 고르는 query가 없음.

Credit:
  text next-loss는 lexical continuation을 줄 수 있지만 sound-meaning 축을 독립 귀속하지 못함.

LegalOutput:
  GLIM-C에서 가능.
```

## 성공원리·근본·형식·공학 카드

```text
성공원리:
  canonical proper-part law의 lexical sharing 가능성은 유지.

근본:
  모음 극성·자음 긴장도·반복은 raw GLIM literal로 직접 실행 가능.

형식:
  lexical rewrite는 닫히지만 일반 address-content-query 계약은 닫히지 않음.

공학:
  작은 lexical prior table은 가능하나 general relation rail을 대체하지 못함.

generic 부분:
  장면 의미, semantic axis, discourse selection은 별도 learner가 소유.

GLIM 고유분:
  일반 text-only nonlocal mass와 matched BPC ownership은 미측정.
```

## 판정

```text
맞음:
  sound symbolism은 자연 token으로 실제 쓰이며 특수 child-directed domain에서는 합계 6.1%다.

틀림:
  이 6.1% 전부가 GLIM text proper-part로 읽히는 비국소 의미관계다.
  general full-LM 5% 관문을 통과했다.

현재 판정:
  PHONOSEMANTIC_GENERAL_LM_GATE_CLOSED.
  음상법칙의 폭·사전·domain을 바꿔 코드·학습·GPU를 열지 않는다.
```

Cycle38·86·125의 음상징 계열은 general GLIM-P 후보로 봉인한다. 이후에는 의태어 사전,
아동어, 감정·색채 subset을 새 목표로 승격하지 않는다.

`ACTIVE_SEARCH_CONTINUES`.
