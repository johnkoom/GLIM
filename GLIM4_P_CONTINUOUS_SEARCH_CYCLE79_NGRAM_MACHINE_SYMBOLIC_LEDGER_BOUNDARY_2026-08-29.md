# GLIM4-P 연속탐색 Cycle 79 — N-Gram Machine의 symbolic ledger 경계

## 질문

큰 symbolic ledger를 허용하면, GLIM bit와 작은 학습기를 결합해 learned parameter를 크게
줄이면서 여러 사실을 exact join할 수 있는가?

## 외부 양성

Yang et al., *Learning to Organize Knowledge and Answer Questions with N-Gram Machines*는
다음 구조를 실제로 보였다.

- 원문 각 조각을 discrete symbol tuple 하나로 저장한다.
- tuple은 hash/index로 미리 색인한다.
- 질문은 prefix/suffix lookup과 중간 변수로 이루어진 program으로 바뀐다.
- executor는 여러 lookup 결과를 변수로 연결해 deterministic join을 수행한다.
- synthetic bAbI에서 일부 task 100%를 달성했고, 최대 1천만 문장의 life-long bAbI에서도
  질의시간과 정확도가 story length에 의존하지 않는 결과를 보고했다.
- 학습기는 knowledge encoder/decoder/programmer의 작은 GRU seq2seq였고 bAbI 설정의
  hidden·embedding dimension은 각각 8이었다.

근거: https://arxiv.org/abs/1711.06744

이는 `큰 D + 작은 Theta + exact symbolic execution`이 공학적으로 가능한 조합이라는
직접 양성이다. 즉 **장부가 커도 learned parameter를 작게 두는 것 자체는 가능**하다.

## 성공 원인

1. storage와 learned weights를 분리했다.
2. corpus를 질의 때 매번 읽지 않고 index를 선계산했다.
3. exact program executor가 multi-hop 결과를 조립했다.
4. auto-encoding과 structure tweak가 encoder와 programmer의 discrete symbol 체계를 맞췄다.

## 여섯 메커니즘

| 항목 | NGM의 실제 정의 | 판정 |
|---|---|---|
| State | corpus당 n-gram tuple ledger + indexes | 명시적 context-growing memory |
| Write | neural encoder가 text→tuple 분포 생성 | 의미주소 생성은 dense GRU가 부담 |
| Compose | lookup 결과를 변수로 묶은 program | 실제 exact symbolic join 양성 |
| Read | indexed prefix/suffix function | ledger 크기와 독립적인 indexed query |
| Credit | QA reward + reconstruction + structure tweak | next-token general credit 아님 |
| LegalOutput | extractive answer executor | GLIM-C 합법 next-character 출력과 다름 |

## 자연자료에서 드러난 하중

WikiMovies로 갈 때는 다음 보조가 들어갔다.

- 제공된 entity 목록
- Stanford CoreNLP entity annotation
- entity tag 치환
- anchor entity 앞 3-word window
- movie title context

따라서 자연문에서 predicate·entity·address가 raw symbol만으로 자생했다는 증거는 아니다.
또한 목적은 extractive QA이고 clean next-character LM이나 Transformer 비교가 아니다.

## GLIM에 대한 정확한 귀속

### 맞음

- GLIM-C는 고정 compiler로 두고, 별도 `GLIM-M`에 corpus-growing bit tuple ledger를 둘 수 있다.
- GLIM-P는 작은 discrete program/controller만 학습하도록 분리할 수 있다.
- 이때 learned parameter는 Transformer보다 획기적으로 작아질 가능성이 있다.
- exact bit key와 index를 쓰면 read 자체에는 dense vector가 필요 없다.

### 틀림

- GLIM bit가 곧 semantic predicate/address라는 주장.
- ledger byte를 제외하고 parameter만 작으니 전체 모델도 작다는 주장.
- exact join만 있으면 일반 next-token prediction이 해결된다는 주장.

### 미확인

- 외부 parser·entity label·dense encoder 없이 raw GLIM bit에서 재사용 가능한 tuple schema와
  query program을 next-bit credit만으로 낳을 수 있는가.

## 근본·형식·공학 참고사항

- 근본: GLIM bit의 고유 양성은 exact reversible character program과 legal composition이다.
  semantic tuple은 별도 귀납 대상이다.
- 형식: ledger row 수는 corpus와 함께 `O(T)`로 자랄 수 있지만 parameter 수 `|Theta|`와는
  독립이다. 총비용은 `|Theta| + |D| + |Index(D)| + peak W(T)`로 보고한다.
- 공학: hash index는 질의시간을 줄이지 storage를 없애지 않는다. update·delete·collision과
  disk/RAM bandwidth를 별도 측정해야 한다.

## 새로 열린 방향과 금지선

보존할 방향은 `GLIM-C / GLIM-M / GLIM-P` 삼분리다.

```text
GLIM-C: 고정 가역 compiler + legal output
GLIM-M: 큰 exact bit-tuple ledger + index
GLIM-P: 작은 schema/query-program inducer
```

그러나 NGM 코드를 그대로 GLIM에 붙이면 vector GRU와 외부 의미주소가 하중을 지므로
GLIM 고유 알고리즘이 아니다. 다음 이론 관문은 GLIM-P가 **벡터 없이** raw GLIM event에서
predicate와 join program을 만드는 규칙을 제시하는 것이다.

## 판정

`POSITIVE_ARCHITECTURE_PRECEDENT__BLOCKED_ON_RAW_GLIM_ADDRESS_BIRTH`.

큰 장부+작은 parameter의 가능성은 확인됐다. GLIM 고유 일반 예측 후보는 아직
`READY_FOR_APPROVAL`이 아니다. 코드·학습·GPU 없음.
