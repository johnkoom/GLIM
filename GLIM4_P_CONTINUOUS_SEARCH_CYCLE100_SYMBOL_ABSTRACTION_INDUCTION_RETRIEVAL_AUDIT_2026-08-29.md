# GLIM4-P 연속 이론탐색 100차 — 기호추상화·귀납·회수 구조 감사

작성일: 2026-08-29  
상태: `RAPI_ARCHITECTURE_EXTERNALLY_CONVERGENT__GROUNDING_REMAINS_NEURAL_OR_SUPPLIED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 최신 문헌의 공통 구조

Yang et al.(ICML 2025)은 Llama3-70B의 abstract reasoning 회로를 세 단계로 분해했다.

```text
symbol abstraction heads
  -> input token relation을 abstract variable로 변환

symbolic induction heads
  -> abstract variable sequence의 rule을 귀납

retrieval heads
  -> 예측된 variable에 결속된 값을 회수
```

이는 단순한 `긴 문맥 보존`이 아니라 현재 GLIM-P 병목을 정확히 세 조각으로 나눈다.

## 다른 두 결과의 경계

Generalized Induction-Head Model(GIM, NeurIPS 2025)은 exact n-gram match와 neural similarity
metric의 fuzzy match를 결합한 retrieval model이다. 언어모델링에서 interpretable baseline보다
next-token prediction을 최대 25 percentage point 개선했지만, 의미적으로 유사한 sequence를
찾는 부분은 neural metric이 담당한다.

KR 2026의 STRIPS world-model 연구는 action trace의 next-token prediction으로 unseen state/goal에
일반화되는 planning model을 얻었다. 그러나 action symbol과 STRIPS domain이 이미 주어진 통제된
환경이며 두 architecture 모두 Transformer다. symbolic bias를 넣은 판은 오히려 최적화가 더
어렵고 더 많은 data가 필요했다.

## RAPI와의 구조적 대응

RAPI가 Cycle82~85에서 만든 closed certificate는 최신 Transformer 내부에서 관찰된 세 단계와
다음처럼 대응한다.

```text
symbol abstraction = E_p + D_p
  raw GLIM fact에서 p(arguments)를 만들고 필요한 leaf로 되돌림

symbolic induction  = H_p
  p 사이의 time-directed causal clause

retrieval           = H_p -> NextChoice(site,branch)
  current query에 결속된 legal branch proof mass 회수
```

따라서 RAPI의 모듈 분해는 임의 조합이 아니라, 실제 강한 모델에서 발견된 load-bearing
reasoning pipeline과 외형상 수렴한다. 특히 decoder만으로 query가 생기지 않고 별도 retrieval
head가 필요하다는 Cycle83 교정도 문헌 구조와 일치한다.

## 그러나 비어 있는 정확한 한 칸

세 문헌 모두 첫 단계의 관계 발견을 다음 중 하나에 맡긴다.

```text
Transformer attention/hidden geometry
neural similarity metric
supplied symbolic action/schema
```

GLIM 목표는 이 셋을 쓸 수 없다. exact identity/equality만 쓰면 TOKEN 불변이고, canonical
proper-part만 쓰면 지금까지 자연 비국소 질량이 작다. 따라서 새 문헌은 RAPI의 architecture를
지지하지만 raw GLIM symbol abstraction의 Write를 제공하지 않는다.

## 여섯 메커니즘 갱신

```text
State:       RAPI certificate+ledger로 정의됨
Write:       raw semantic abstraction grounding 미해결
Compose:     H의 fixed-theory causal composition 정의됨
Read:        retrieval/NextChoice 분리가 외부 구조로 지지됨
Credit:      next-token loss가 세 단계 학습에 충분할 수 있음은 neural 판에서 확인
LegalOutput: GLIM-C로 정의됨
```

새로 강해진 것은 `Compose/Read architecture의 타당성`이고, 비어 있는 것은 여전히 `Write의
non-neural raw grounding`이다.

## matched gate

```text
TRUE proper-part abstraction의 nonlocal mass >= 5%       미달/미확인
local fixed base 대비 >= 0.05 BPC                        미확인
TRUE-SHUFFLE, TRUE-TOKEN 각각 >= 0.03 BPC               미달/미확인
raw-leaf necessity >= 80%                                자연 certificate 없음
```

Transformer 내부에서 symbolic mechanism이 나타났다는 사실은 GLIM matched ownership이 아니다.

## 판정

```text
맞음:
  abstraction -> induction -> retrieval 분해는 일반 추론의 유력한 실제 구조다.
  RAPI의 E/D -> H -> NextChoice 설계방향은 이 구조와 정합적이다.

틀림:
  Transformer에서 기호회로가 나타났으니 GLIM도 attention 없이 같은 abstraction을 얻는다.

미확인:
  raw canonical GLIM과 next-loss만으로 reusable semantic symbol을 발명한다.
```

최종 상태는
`MECHANISM_TOPOLOGY_SUPPORTED__NONVECTOR_NATURAL_SYMBOL_ABSTRACTION_STILL_MISSING`.

RAPI를 폐기하지 않지만 READY로 올리지 않는다. 코드·학습·GPU도 열지 않는다. 다음 탐색은
induction/retrieval을 다시 설계하지 않고, 자연 raw symbol abstraction을 vector geometry나 supplied
schema 없이 만든 직접 증거에만 집중한다.

## 문헌

- Yang et al., `Emergent Symbolic Mechanisms Support Abstract Reasoning in Large Language Models`,
  ICML 2025: https://proceedings.mlr.press/v267/yang25c.html
- Kim et al., `Interpretable Next-token Prediction via the Generalized Induction Head`, NeurIPS 2025:
  https://www.microsoft.com/en-us/research/publication/interpretable-next-token-prediction-via-the-generalized-induction-head/
- Núñez-Molina et al., `From Next Token Prediction to (STRIPS) World Models`, KR 2026:
  https://proceedings.kr.org/2026/101/

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE73_LEXINVARIANT_K_RESOLVER_BOUND_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE82_REVERSIBLE_PREDICATE_INVENTION_SYNTHESIS_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE83_RAPI_LEDGER_QUERY_COST_AUDIT_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE84_RAPI_CERTIFIED_CREDIT_SYNTHESIS_2026-08-29.md`
