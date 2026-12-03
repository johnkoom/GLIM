# GLIM4-P 연속탐색 Cycle 155 — lexical override 하한과 raw 구조유도 환원

작성일: 2026-08-30  
판정: `NEW_NECESSARY_CONDITION__LEXICAL_EXCEPTION_MDL_MUST_BE_EXPLICIT__NO_READY_CANDIDATE`

## 활성 GOAL 카드

```text
목표:
  raw GLIM 문자-비트와 합법 실행이 사라지지 않은 채 동적 문맥관계를 학습·보존·선택 읽기한다.

미해결 병목:
  조립 가능한 형태규칙과 조립 불가능한 lexical identity를 함께 보존하면서도
  token row·dense embedding·corpus suffix 장부로 우회하지 않는 상태 대수가 없다.

이번 범위:
  외부 분석기 없는 raw morphology induction 문헌과 lexical exception 정보하한만 감사한다.

금지:
  새 코드, CPU/GPU 실행, morphology tokenizer를 GLIM-P로 승격, 닫힌 ledger/SDD/WFA 재포장.
```

## 새 1차 문헌이 실제로 보인 것

2025 `Unsupervised Morphological Tree Tokenizer`는 주석된 형태분석기 없이 raw corpus의
self-supervised objective로 word 내부 tree를 유도한다. 따라서 `외부 형태소 분석기가 없으면
symbol birth가 불가능하다`는 강한 명제는 틀리다.

그러나 성공 경로는 GLIM-P 조건과 다르다.

1. character를 embedding으로 초기화한다.
2. constituent는 split별 composition vector의 weighted average이며 composition 함수는
   multi-layer Transformer다.
3. 순수 조립만으로는 morpheme를 설명할 수 없다고 보고, heuristic morpheme vocabulary의
   별도 morpheme embedding으로 조립표현을 덮어쓰는 `MorphOverriding`을 둔다.
4. 최종 tokenizer도 induced tree뿐 아니라 vocabulary matching과 corpus count를 사용한다.

즉 이 연구는 **raw 구조유도 가능성**은 보였지만, 그 성공의 핵심은 dense context state와
lexical atom table을 동시에 허용한 것이다. raw 입력이라는 사실만으로 무벡터·무장부가 되지 않는다.

근거:
- https://aclanthology.org/2025.findings-acl.1146/
- https://aclanthology.org/2025.findings-acl.1146.pdf

## lexical override 정보하한

서로 조립법으로 설명되지 않는 `N`개 lexical form이 각각 `R`가지 서로 다른 predictive behavior 중
하나를 독립적으로 가진다고 하자. 모든 할당을 exact하게 구별하려면 가능한 사전 수가 `R^N`이므로
공유법칙 밖의 기억은 최소

```text
M_exception >= log2(R^N) = N log2(R)
```

bit가 필요하다. 허용 오류 `e`에서도 기존 left-inverse/Fano 하한의 lexical 특수화로

```text
M_exception >= N[log2(R) - h2(e) - e log2(R-1)]
```

가 남는다. `phi(character)`가 가역이라는 사실은 form identity를 줄이지 않으므로 이 하한을 없애지
못한다. GLIM이 줄일 수 있는 것은 natural lexicon에서 **공유 가능한 부분**의 description length뿐이다.

이것은 `어휘 장부가 무조건 나쁘다`는 뜻이 아니다. 인간·LM 모두 비합성 lexical fact를 기억해야 한다.
정확한 결론은 예외 메모리를 0이라고 숨기거나, dense embedding 안에 넣고 GLIM 소유라고 부르면 안 된다는
것이다.

## Cycle153 관문의 보강

단순 `D_CTRL-D_TRUE`만 재면 induced lexicon·예외 row·search 비용을 공짜로 숨길 수 있다. 다음부터는
total two-part code를 직접 비교한다.

```text
L_total(G)
  = L(shared_predictive_law_G)
  + L(lexical_exceptions_G)
  + L(data | law_G, exceptions_G)

required:
  [L_total(CONTROL) - L_total(TRUE)] / heldout_char_bits >= 0.03 BPC
  covered nonlocal legal-choice mass >= 5%
  same data order, compute/search budget, group support and output contract
```

`L(lexical_exceptions)`에는 type rows, induced vocabulary, tree/DAG nodes, rule selection bits를 모두 넣는다.
TOKEN/SHUFFLE이 같은 수의 예외를 허용받지 못하면 matched control이 아니다.

## 성공 원리와 비동형 조건

```text
검증된 원리 A:
  미래예측 증거를 버리지 않고 address와 content를 분리한다.

검증된 원리 B:
  pure composition으로 못 설명하는 lexical identity에는 override capacity가 필요하다.

GLIM 근본:
  legal program과 proper-part sharing은 shared law의 후보를 공급하지만 lexical meaning은 공급하지 않는다.

새 필요조건:
  canonical partial-code law가 nonlocal prediction에서 필요한 lexical exception의 total MDL을
  matched TOKEN/SHUFFLE보다 실제로 줄여야 한다.

가장 싼 반례:
  예외·search 비용을 포함하면 TRUE total MDL 이득이 0.03 BPC 미만이거나 적용질량이 5% 미만이다.
```

이 조건은 아직 `State/Write/Compose/Read/Credit`를 제공하는 알고리즘이 아니다. 자연 양성 없이
override table, adaptor grammar, trie, PSDD를 먼저 만들면 F6/F7과 Cycle74/152의 재탕이다.

## 판정

```text
RAW_UNSUPERVISED_STRUCTURE_BIRTH = POSSIBLE_WITH_DENSE_STATE_AND_LEXICAL_VOCABULARY
VECTOR_FREE_GLIM_P_EVIDENCE = NO
NEW_READY_CANDIDATE = NO
CODE = NOT_WRITTEN
CPU_RUN = NOT_RUN
GPU_RUN = NOT_RUN
NEXT = NATURAL_NONLOCAL_EXCEPTION_MDL_EVIDENCE_WITH_MATCHED_CONTROLS
```

