# GLIM4-P 연속탐색 Cycle 127 — 대규모 어휘층에서 비국소 관계로 가는 다리 감사

작성일: 2026-08-29  
판정: `LARGE_TYPE_MASS_LOCAL_PHONOTACTICS__NO_RAW_NONLOCAL_RELATION_BRIDGE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 질문

고유어·한자어·외래어의 음소배열 차이는 의태어보다 훨씬 큰 어휘집합에 적용된다. raw 한글
proper-part로 작은 어휘층 상태를 만들면, 이것이 GLIM 고유의 고질량 의미·문맥 rail이 될 수
있는가?

## 자연자료에서 확인된 양성

박나영(2015)은 어휘자료의 음소배열 제약을 Maximum Entropy 문법으로 학습해 단어가 고유어인지
한자어인지 예측하는 모형을 제안했다. 예를 들어 한자어에는 어말 설정 장애음이 허용되지 않는
차이가 있으며, 표면 음운 proper-part에 실제 어휘층 신호가 있다는 근거다.

Jo(2024)의 서울말 음소배열 실험은 세종말뭉치에 최소 1회 나온 표준어 중 고유어 5,335개,
한자어 32,702개, 합계 38,037개의 **빈도 비가중 단일형태소 type**을 사용했다. 결합 lexicon으로
학습한 MaxEnt 점수와 193개 비단어에 대한 인간 적합성 평정의 상관은 0.73이었다. 즉 작은
음소배열 법칙이 큰 type 집합의 word-form 적합성을 설명할 수 있다는 양성은 강하다.

그러나 이것은 자연 token 적용질량이 아니다. 결합 집합의 85.97%가 한자어 type이었고,
연구 자체도 일반 화자가 고유어와 한자어를 신뢰성 있게 구별하지 못한다는 가정 때문에 분리
lexicon이 아닌 결합 lexicon을 주 분석에 사용했다. 입출력 목표도 의미관계가 아니라 비단어의
국소 음운 적합성이다.

## 비국소 다리의 직접 반례

어휘층 신호를 문법표지와 결합해도 표면형 하나가 비국소 관계를 결정하지 않는다. Park &
Park(2026)의 KLUE dependency treebank 감사에서 관형형 어미 `ETM`의 생산적 관계절형 사용은
분석 사례의 39.4%였고, 나머지는 형용사·계사·의존명사·양태·시간·연어 등 여러 구조였다.
관계절형을 가르려면 술어 종류, 보조용언 구조, 논항구조 적합성, 머리명사 제약, 어휘화 패턴을
추가로 봐야 했다. 따라서 canonical 형태표지의 존재만으로 비국소 relation type과 query가
식별되지 않는다.

## 여섯 메커니즘

```text
State:
  현재 단어의 proper-part 음소배열 제약 위반값과 잠재 어휘층 z는 작게 둘 수 있다.

Write(address,value):
  단어 내부 feature count는 raw GLIM에서 쓸 수 있다.
  그러나 native/Sino/loan z를 확정하려면 사전의 어원 label이 필요하고,
  무주석 mixture로 만들면 label 없는 국소 form cluster까지만 생긴다.

Compose:
  제약 점수는 단어 내부에서 합성되지만 경계에서 reset된다.
  z 또는 ETM을 선행절 내용·머리명사·술어 논항과 합성하는 연산은 없다.

Read(query,state):
  다음 자모/단어형의 음운 적합성은 읽을 수 있다.
  어느 antecedent·predicate·semantic relation을 현재 legal query에 대입할지는 읽지 못한다.

Credit:
  word-form next-choice NLL과 MDL은 가능하다.
  어원 분류 loss는 외부 label이며, 비국소 의미 credit으로 바꾸면 generic context learner가 필요하다.

LegalOutput:
  음운 점수는 GLIM-C legal branch에만 더해 정확히 정규화할 수 있다.
```

## 환원

```text
어원 label을 공급한다
  -> supplied lexical schema; GLIM-P의 raw Write가 아님

raw next-loss로 z를 만든다
  -> word-local phonotactic mixture; identity·meaning·scope가 없음

z와 먼 문맥의 상관을 occurrence별 저장한다
  -> co-occurrence/context ledger

z에서 semantic relation을 학습한다
  -> vector/graph/program selector 중 하나가 실제 relation rail을 소유
```

수치 가중치가 있다는 이유만으로 탈락시키는 것은 틀리다. MaxEnt weight는 embedding과 같지
않으며, 국소 word-form rail로는 유효하다. 탈락 이유는 **배운 충분통계가 어휘층 의미나
비국소 query가 아니라 음운 적합성**이고, 사전 label 없이 그 다리를 닫는 Write/Read가 없기
때문이다.

## 근본·형식·공학 판정

```text
근본 구조:
  자모 proper-part는 어휘층별 음소배열 제약의 실제 입력이고 word-form parameter sharing을 준다.

형식:
  작은 finite/weighted phonotactic state는 단어형 분포의 충분통계가 될 수 있다.
  하지만 같은 z를 가진 서로 다른 단어·절의 의미관계를 구별하지 못한다.

공학:
  국소 scorer는 싸고 type 수가 커도 규칙 bank는 작다.
  비국소 내용을 보충하는 순간 exact ledger 또는 generic latent/selector 비용이 다시 생긴다.
```

## 판정

```text
맞음:
  canonical GLIM proper-part에는 의태어보다 훨씬 넓은 어휘층·음운 통계가 있다.
  큰 lexicon을 작은 국소 법칙으로 설명하는 것은 가능하다.

틀림:
  큰 type 수 또는 높은 비단어 평정 상관이 general semantic token mass를 뜻한다.
  어휘층 state나 ETM 표지만으로 비국소 relation/content query가 생긴다.

미확인:
  어휘층 proper-part가 matched TOKEN보다 일반 말뭉치의 비국소 residual BPC를 유의하게 줄인다.
```

최종 상태는
`LARGE_TYPE_MASS_LOCAL_PHONOTACTICS__NO_RAW_NONLOCAL_RELATION_BRIDGE`다. Cycle93/95의
tier-skip을 어휘층별로 확장하거나 MaxEnt 제약 수를 튜닝하지 않는다. 이는 GLIM-C word-form
rail의 양성이지 새 GLIM-P relation rail이 아니다. 코드·학습·GPU는 열지 않는다.

## 문헌

- 박나영, `고유어와 한자어의 비교 음소배열제약`, 2015:
  https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART001991480
- Jo, `How tight is the link between alternations and phonotactics?`, 2024:
  https://www.cambridge.org/core/journals/phonology/article/how-tight-is-the-link-between-alternations-and-phonotactics/DF298838A45A423B1FB704A6F135D40E
- Park & Park, `Annotating Korean adnominal ending constructions in corpus data`, 2026:
  https://arxiv.org/abs/2607.03681

## 내부 경계

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE74_MORPHOLOGICAL_ROLE_ADDRESS_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE86_NATURAL_CERTIFICATE_OWNERSHIP_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE93_TIER_SKIP_SUBREGULAR_STATE_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE95_RAW_KOREAN_TSL_GROUNDING_GAP_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE119_CONNECTIVE_ALLOMORPH_BOUNDARY_AUDIT_2026-08-29.md`
