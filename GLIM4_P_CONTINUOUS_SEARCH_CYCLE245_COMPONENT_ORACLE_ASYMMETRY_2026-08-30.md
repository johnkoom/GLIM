# GLIM4-P 연속탐색 Cycle 245 — 출력성분·과거관계 oracle 비대칭

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__GLIM_REVEALS_OUTPUT_COMPONENTS_NOT_HISTORY_RELATION_COMPONENTS`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU_ORACLE = NOT_RUN
GPU = NOT_RUN
GLIM_P_READY_FOR_APPROVAL = NO
```

## 잠긴 목표

글자를 GLIM bit로 직접 치환한 상태에서 벡터 전처리 없이 동적 의미·문맥 관계를 학습·보존·선택
읽기하는 일반 예측기관을 찾는다. 학습기와 장부는 분리할 수 있지만, 둘 다 GLIM bit의 합법 실행·조립
구조에서 이점을 얻어야 한다. 장부의 존재 자체는 실패가 아니며, route를 만들지 못한 장부를 의미
학습기로 승격하는 것이 실패다.

## 최근 문헌에서 확인한 공통 전제

| 계열 | 성공에 먼저 주어진 것 | GLIM으로 바로 이전되지 않는 이유 |
|---|---|---|
| French neurosymbolic NLI | CamemBERT의 POS·문법 태그 | 외부 neural 표현이 component를 선행 제공 |
| neurosymbolic reasoning | LLM hidden state를 neurosymbolic vector로 encode | vector 전처리에서 GLIM bit 고유 경로가 사라짐 |
| SymBa | symbolic solver가 부족한 정보를 LLM에 질의 | relation query가 외부 solver·LLM에 이미 있음 |
| L*LM DFA 학습 | expert demonstration과 LLM membership query | passive next-bit 학습에 없는 teacher query |
| Expansion Span | attention retrieval과 pretrained representation | source 선택기가 vector로 선행 제공 |
| neural observability | Transformer embedding-state trajectory | 이미 생긴 vector state의 관측성 분석이지 state birth가 아님 |

직접 근거:

- https://aclanthology.org/2025.iwcs-main.21/
- https://aclanthology.org/2025.emnlp-main.1556/
- https://aclanthology.org/2025.naacl-long.124/
- https://proceedings.mlr.press/v288/vazquez-chanlatte25a.html
- https://proceedings.mlr.press/v288/nunez25a.html
- https://proceedings.mlr.press/v288/liu25b.html

## modular concept learning이 주는 정확한 경계

Caulfield와 Seshia의 query-based modular concept learning 결과는 component oracle 없이 cross-product
concept를 membership/equivalence/subset query만으로 배우기 어려울 수 있고, positive example과 component
membership query가 제공되면 tractable해짐을 보인다.

- https://proceedings.mlr.press/v288/caulfield25a.html

이 결과를 GLIM에 그대로 적용했다는 주장은 아니다. 다만 기존 GLIM 성공과 실패를 나누는 원인을 정확히
설명하는 분석도구로 쓸 수 있다.

## GLIM이 실제로 주는 oracle

```text
output component oracle:
  관측된 다음 GLIM code -> C/J/T, legal choice, compiler transition
  GLIM-C -> 합법 output candidate 열거

history relation component oracle:
  raw prefix -/-> source occurrence
  raw prefix -/-> relation address
  raw prefix -/-> current inverse query
```

첫 oracle은 GLIM4-01의 suffix·LegalOutput 성공과 MTT의 forward candidate scoring이 작동한 이유다.
다음 문자의 후보를 이미 열거한 뒤 각 후보의 GLIM 성분을 읽는 일은 가능하다.

반면 next-bit loss가 직접 붙이는 label은 **출력 branch**다. 과거의 어느 occurrence가 그 branch의 원인인지,
그 occurrence를 어떤 address로 Write해야 하는지, 현재 문맥이 어느 address를 Read해야 하는지는 label하지
않는다. 이 때문에 MTT의 약 +0.03~0.04 BPC 성공도 inverse relation retrieval로 확장되지 않았다.

## 학습기 + 장부가 자동 해결하지 않는 이유

```text
learner: shared law를 찾는다
ledger: law로 설명되지 않은 value·count·exception을 보존한다
```

이 역할분리는 유효하다. 그러나 residual ledger는 이미 정의된 key에 값을 저장할 뿐, 서로 다른 표면
history를 같은 관계 address로 모으는 Gather route를 만들지 않는다. component law 뒤에 exact residual을
붙이는 제안도 raw relation component가 없으면 Cycle214·215·221의 반복이다.

따라서 장부의 크기를 줄이는 것과 의미 관계를 학습하는 것은 별도 주장이다.

## 여섯 메커니즘 감사

| 메커니즘 | 현재 확보 | 공백 |
|---|---|---|
| State | suffix와 GLIM-C compiler state | occurrence별 relation state |
| Write | 다음 bit/합법 branch count 기록 | shared relation address에 arbitrary value 기록 |
| Compose | C/J/T 합법 조립 | 비국소 relation의 typed composition |
| Read | 열거된 output candidate scoring | 과거 relation address의 selective inverse read |
| Credit | 다음-bit likelihood | source occurrence와 query route의 공동 credit |
| LegalOutput | GLIM-C로 exact 보장 | relation 선택 문제 자체는 미해결 |

## 다음 후보의 필수조건

새 후보는 다음 둘 중 하나를 먼저 증명해야 한다.

1. write 시점과 read 시점 양쪽에 존재하는 raw observable intervention에서 같은 history component query를
   계산한다. 이 query는 finite 문법 feature가 아니라 임의 content identity를 운반하고, 자연 질량
   `>=5%`, matched ownership `>=0.03 BPC`를 만족해야 한다.
2. component oracle 없이도 address·value·query를 식별하는 다른 state algebra와 그 식별가능성 정리를
   제시한다.

이 조건 전에는 장부 압축, grammar lift, residual 보존을 새 의미 학습기로 부르지 않는다.

## 판정

```text
맞음:
  GLIM bit 구조를 learner와 ledger 양쪽에서 이용하는 방향은 유효하다.
  GLIM-C는 output-side component oracle이라 합법 후보 scoring과 장부 factorization에 실제 이점이 있다.

틀림:
  출력성분 oracle만으로 과거의 relation address와 inverse query도 생긴다.
  learner와 residual ledger를 결합하면 route 공백이 자동으로 해결된다.

미확인:
  raw history 양쪽에서 재계산 가능한 GLIM-owned component query가 자연언어에 충분한 질량으로 존재하는가.
```

따라서 이 Cycle은 새 후보가 아니라 **발명 위치를 더 좁힌 진척**이다. 다음 탐색은 장부 형식이 아니라
history relation component를 식별하는 raw 비대칭 증거 또는 non-oracle state algebra에만 허용한다.
