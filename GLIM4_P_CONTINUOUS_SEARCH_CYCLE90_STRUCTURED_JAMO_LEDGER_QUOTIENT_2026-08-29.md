# GLIM4-P 연속탐색 Cycle 90 — 구조적 자모 장부 quotient의 유한규모 crossover

작성일: 2026-08-29  
대상: `GLIM4-P/RAPI-SR`  
상태: `LOCAL_LEDGER_ROW_COMPRESSION_SUPPORTED__NONLOCAL_STATE_NOT_OBTAINED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
질문:
  큰 GLIM bit장부를 허용하면 trainable parameter를 크게 줄이면서도
  장부의 총정보량까지 줄일 수 있는가?

직접 메커니즘:
  full-form relation key들을 canonical GLIM proper-part law의 동치류로 quotient하고,
  class value와 불일치 예외만 succinct retrieval에 저장한다.

비동형 관문:
  단순 suffix/context cache가 아니라 같은 자연법칙을 공유하는 여러 표면형의
  distinct stored row 수가 matched SHUFFLE/TOKEN보다 실제로 작아야 한다.
```

## 새 자연자료 양성과 성공 원인

EACL 2023의 three-hot 자모 구조는 음절 embedding/decoder parameter를 11.4M에서 36k로
99.6% 줄이면서 번역 품질을 유지했다. 이는 한글 조립규칙이 full-syllable 독립행을 공유행으로
바꿀 수 있다는 직접 양성이다.

LoResMT 2025는 같은 Transformer를 고정하고 음절·byte·자모 tokenization을 비교했다.
저자원·제한어휘에서 자모가 일관되게 우세했고, 작은 어휘에서 음절형보다 짧은 sequence를
만들었다. 반대로 고자원에서는 자모와 음절의 최고 결과 차이가 0.3 BLEU 이내여서 자모의
일반적인 품질우위는 확인되지 않았다.

ACL Findings 2026의 SCRIPT는 자모·획·문자·subword·word granularity를 ablation했다.
자모 구조가 가장 좋았고, 생성 이득은 특히 local n-gram 계열 지표와 조사·어미·활용 오류가
많은 과제에서 컸다. 하지만 구현은 embedding, GRU, convolution, cross-attention을 쓰는
Transformer 보강이며 matched random code가 없다.

세 결과에서 공통으로 살아남는 성공 원인은 다음뿐이다.

```text
canonical 초성-중성-종성 경계
  -> 표면 음절을 넘어 같은 형태·음운 부분을 정렬
  -> 독립 vocabulary/ledger row를 공유
  -> 작은 parameter와 저자원 일반화
```

비국소 의미상태나 임의 관계의 address/query가 생겼다는 증거는 아니다.

## 장부 row quotient 정리

동일한 배포 예측함수를 full-form key 장부로 저장할 때 distinct key 수를 `m`, 각 value와
membership 비용을 각각 `r`, `f` bit라 하자. Cycle87의 succinct static retrieval을 쓰면

```text
B_full approximately (1+epsilon) * m * (r+f)
```

이다.

canonical GLIM proper-part만으로 계산되는 quotient `q(k)`가 full key들을 `g`개 class로
묶고, class value와 달라 별도 저장해야 하는 예외가 `e`개라 하자. quotient rule의 고정·학습
비용을 `B_q`라 하면 단순한 동일 bit 폭에서

```text
B_GLIM approximately B_q + (1+epsilon) * (g+e) * (r+f)
```

이므로 총장부 승리의 정확한 조건은

```text
g + e + B_q / ((1+epsilon)(r+f)) < m
```

이다. 즉 GLIM bit 자체가 값을 지우는 것이 아니라, 많은 full-form이 같은 proper-part law를
공유하고 예외율이 충분히 낮을 때만 장부 행 수를 줄인다.

반대로 임의 semantic relation처럼 class 내부 값이 독립이면 `e`가 거의 `m-g`가 되어 이득이
사라진다. 이는 arbitrary-binding 정보하한과 모순되지 않는다.

## RAPI-SR에 넣었을 때의 여섯 메커니즘

```text
State:
  (proper-part quotient rule q, class retrieval R_q, exception retrieval E, prompt Delta)

Write(address,value):
  이미 인증된 relation key k를 q(k)에 누적한다.
  class value와 불일치하면 E에만 쓴다.

Compose:
  같은 q 아래 class sufficient counts를 합치고 namespace-shift된 예외를 union한다.

Read(query,state):
  인증된 query key의 exact exception을 먼저 읽고, 없으면 q(key)의 class value를 읽는다.

Credit:
  heldout legal NLL + B_q + bits(R_q) + bits(E) + p95 bits(Delta).

LegalOutput:
  읽은 residual을 GLIM-C의 합법 branch에만 적용하고 exact normalize한다.
```

이 구성은 구현 가능한 저장 backend이고 full-row 장부와 저장표현이 다르다. 그러나 `k`와
query를 만드는 natural certificate는 여전히 외부에 있다. 형태·음운 local branch에서는
GLIM-C가 이를 공급할 수 있지만, 일반 비국소 관계에서는 RAPI의 기존 병목이 그대로다.

## matched 사전관문

향후 자연 certificate가 생긴 경우에만 다음을 한 번 측정한다.

```text
train-only q construction
same m/r/f, class capacity, frequency, legal-choice count
TRUE vs SHUFFLE vs TOKEN:
  g, e, B_q, total deployed bits, heldout BPC

통과:
  B_GLIM < min(B_SHUFFLE, B_TOKEN)
  TRUE-SHUFFLE >= 0.03 BPC
  TRUE-TOKEN   >= 0.03 BPC
  nonlocal-only incremental ownership >= 0.03 BPC
```

현재 문헌은 자모 대 byte·음절 ablation까지만 있고 SHUFFLE, 장부 row 수, 비국소 증분을
보고하지 않았다. 따라서 이 관문을 열 증거는 아직 없다.

## 근본·형식·공학 판정

```text
근본:
  글림의 초·중·종 proper-part가 동일 형태규칙의 canonical 주소를 제공한다.

형식:
  이득은 quotient class 공유와 낮은 exception entropy에서만 발생한다.

공학:
  작은 rule parameter + near-entropy static bit장부는 실제 배포구조가 될 수 있다.

한계:
  local 형태·음운 성공을 nonlocal 의미관계 state로 확대할 수 없다.
```

## 문헌

- `Parameter-Efficient Korean Character-Level Language Modeling`, EACL 2023:
  https://aclanthology.org/2023.eacl-main.172/
- `Jamo-Level Subword Tokenization in Low-Resource Korean Machine Translation`, 2025:
  https://aclanthology.org/2025.loresmt-1.8/
- `SCRIPT: A Subcharacter Compositional Representation Injection Module`, 2026:
  https://aclanthology.org/2026.findings-acl.104/

## 판정

```text
맞음:
  큰 장부를 허용하면 GLIM은 trainable parameter를 획기적으로 줄일 수 있다.
  proper-part law가 반복되면 장부 자체도 full-token 장부보다 작아질 수 있다.

틀림:
  무벡터라서 장부가 반드시 커진다.
  GLIM bit만 쓰면 arbitrary relation 장부도 자동으로 압축된다.

미확인:
  비국소 자연관계에서 g+e가 matched controls보다 충분히 작다.
```

최종 상태는
`POSITIVE_STORAGE_PRINCIPLE__GLIM_PROPER_PARTS_CAN_QUOTIENT_LOCAL_LEDGER_ROWS`.

이는 RAPI-SR의 유효한 backend 정리지만 독립 general predictor 후보는 아니다. 코드·학습·GPU는
열지 않는다. 다음 탐색은 이 quotient가 local morphology를 넘어서는 자연 비국소 class를
갖는지에만 제한한다.
