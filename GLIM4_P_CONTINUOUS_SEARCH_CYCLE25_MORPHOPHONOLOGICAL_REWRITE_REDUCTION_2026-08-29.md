# GLIM4-P 연속 이론탐색 25차 — 형태음운 rewrite transducer 환원

작성일: 2026-08-29  
상태: `CYCLE_25_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_25
```

## 후보

GLIM의 초·중·종 literal에 걸리는 국소 rewrite law로 어간·어미 결합과 음운교체를 학습하고,
법칙을 다음 글자 예측에 직접 실행한다.

형태는 다음처럼 닫힌다.

- State: 현재 GLIM 형태소 program과 bounded rewrite control
- Write: 관측된 교체쌍에서 feature-conditioned rewrite rule 생성
- Compose: 어간 program과 어미 program의 rule composition
- Read: 각 legal continuation의 normal form과 법칙 지지량
- Credit: 법칙 사용 전후 heldout next-choice log loss
- LegalOutput: GLIM-C normal form만 출력

## 양성 문헌과 경계

Comonadic Morphophonology는 Finnish 형태음운 규칙을 local context의 함수로 만들고,
13개 compositional arrow로 기존 874 continuation class를 대체하며 분석/생성 양방향 재사용을
보였다. 즉 `국소 문자특징 -> 공유 rewrite law` 자체에는 강한 압축 원리가 있다.

근거: https://aclanthology.org/2026.scil-main.10/

그러나 이는 이미 주어진 형태음운 분석과 규칙을 더 잘 표현하는 GLIM-C형 결과다. raw corpus의
next-bit loss만으로 어떤 두 표면형이 같은 어간인지, 어디가 어미인지 발견하는 Write를 주지
않는다.

## 자연자료에서 생기는 순환

1. 형태소 경계와 동일 어간 쌍을 주면 rewrite law는 학습 가능하지만 외부 분석기가 의미주소를
   제공한 것이다.
2. 경계와 쌍을 raw corpus에서 찾으려면 분포상 대체가능 문맥이나 edit-pair retrieval이 먼저
   필요하다.
3. 대체문맥은 Brown/ADIOS/two-sided substitution 계열이고 이미 자연 direct gate를 실패했다.
4. edit-pair와 예외를 단어별로 저장하면 morphology ledger/echo cache다.
5. rule 후보를 일반 program search로 고르면 cycle 15와 20의 program/anti-unification 문제다.

## 로컬 증거

- morpheme seam-flow: seam 고유 gain 문 실패.
- persistent morphology connection: connection-local 및 second-state gain 실패.
- causal morphological echo: canonical fallback과 control ownership 실패.
- reusable canonical law 고유질량: `0.002122 choice-BPC`.

## 판정

`BLOCKED_AS_GLIM_P__VALID_GLIM_C_RULE_SYSTEM_BUT_UNSUPERVISED_BINDING_MISSING`

형태음운 rewrite는 GLIM-C의 강한 구성요소가 될 수 있지만, 현재 기본 GOAL의 일반 의미
Write/Read 기관은 아니다. 외부 형태소 정답을 넣어 P의 성공으로 세거나 이전 substitution
threshold를 조정하지 않는다.
