# GLIM4-P 연속탐색 Cycle 125 — 비의태어 모음·의미 대응 감사

작성일: 2026-08-29  
판정: `NEW_LEXICAL_FORM_MEANING_EVIDENCE__FAILS_NONLOCAL_IDENTIFIABILITY_AND_MASS_GATE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_125
```

## 활성 GOAL 카드

```text
미해결 병목:
  canonical GLIM proper-part가 자연 비국소 relation의 조건부 엔트로피를 TOKEN보다 줄이는가.

이번 증거원:
  의성·의태어 밖의 고유어 동사·형용사에서도 모음 proper-part와 의미자질이 정렬되는가.

직접 관문:
  natural mass >= 5%, nonlocal next-choice gain, TRUE-SHUFFLE/TOKEN ownership,
  State/Write/Compose/Read/Credit/LegalOutput.
```

## 새로 확인한 범위

2015년 *국어 모음의 음상과 의미의 유연성 — 동사와 형용사를 중심으로*의 공개 초록은
일부 고유어 동사·형용사를 분석해 다음 모음-의미 대응률을 보고한다.

```text
/ㅏ/ 약 81%
/ㅓ/ 약 81%
/ㅗ/ 약 85%
/ㅜ/ 약 89%
형용사 전체 약 96%
```

저자가 둔 의미자질은 바깥/진행/확장, 안/감소, 위/밝음, 아래/어두움 같은 음상축이다.
이는 Cycle38의 선별 의태어보다 넓은 어휘범위에서 `형태-의미가 전부 자의적`이라는 강한
명제의 반례다.

근거: https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART002033464

## 증거 한계

공개 초록은 다음을 제공하지 않는다.

- 일반 말뭉치 token frequency와 적용질량
- train/test 분리된 의미예측 또는 next-choice loss
- frequency·length·lexical-origin matched random vowel control
- 현재 문맥이 먼 relation을 골라 읽는 비국소 사용
- 의미자질을 raw next-loss만으로 자생시키는 알고리즘

보고된 퍼센트는 저자가 설정한 음상 의미축과 선별 어휘의 해석 대응률이지, 일반 corpus에서
`H(relation | GLIM proper-part)`가 줄었다는 측정이 아니다.

## 후보 메커니즘 환원

가장 강하게 해석하면 `모음 semantic prior rail`을 생각할 수 있다.

```text
State:
  vowel class별 semantic-axis count와 lexical/context exceptions.

Write(address,value):
  address = word vowel signature, value = semantic axis 또는 주변 context law.

Compose(S_A,S_B):
  class count 합과 exception union만 가능. 두 의미관계의 새 조립법은 없음.

Read(query,state):
  현재 word의 vowel class prior를 읽을 수 있으나 어느 먼 context relation이 query인지 없음.

Credit:
  인간 semantic label이 있으면 가능. raw next-loss만으로 축을 식별하려면
  distributional graph/vector/program search가 추가로 필요.

LegalOutput:
  GLIM-C legal choice normalization으로 가능.
```

## 실패계보 대조

- Cycle38과 달리 의태어에만 한정된 보고는 아니다.
- 그러나 새 상태 불변량은 없다. semantic axis가 외부에서 주어지면 supervised schema이고,
  주어지지 않으면 raw context에서 axis를 만드는 기존 graph/vector/program 병목으로 돌아간다.
- word 내부 proper-part prior는 nonlocal address-content binding이 아니며, generic predictor의
  의미 rail을 대체하지 않는다.

따라서 Cycle38의 단순 반복은 아니지만 READY 후보로 승격할 비동형 메커니즘도 아니다.

## 근본·형식·공학 카드

```text
근본:
  GLIM 중성 proper-part가 lexical semantic prior와 정렬될 가능성은 의태어 밖에서도 존재한다.

형식:
  semantic-axis Write와 inverse contextual Read가 닫히지 않았다.

공학:
  검증되면 rare/OOV lexical prior의 작은 shared table이 가능하지만 일반 relation memory는 남는다.

generic 부분:
  의미축 식별, context relation 학습, selection은 아직 전부 generic 미해결부다.

GLIM 고유분:
  matched controls보다 나은 vowel-class conditional entropy만 주장 가능하나 측정 없음.

미확인:
  자연 적용질량 5%, nonlocal BPC 0.05, TRUE-control 0.03 관문 통과.
```

## 판정

```text
맞음:
  한국어 자모 proper-part와 의미의 정렬은 의태어만의 가능성으로 완전히 닫히지 않는다.

틀림:
  공개 대응률만으로 GLIM semantic memory나 일반 예측기관이 성립한다.

현재 판정:
  NEEDS_NATURAL_CORPUS_STRUCTURE_EVIDENCE.
  코드·학습·GPU는 열지 않는다.
```

다음 이론검색은 이 대응이 **선별 어휘형 비율**이 아니라 자연 token 질량과 surrounding-context
conditional entropy에서 재현됐는지, 또는 같은 proper-part law가 먼 문맥 선택까지 연결되는지에만
제한한다.

`ACTIVE_SEARCH_CONTINUES`.
