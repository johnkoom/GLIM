# GLIM4-P 연속 이론탐색 48차 — 외부 Hangul 조립증거 감사

작성일: 2026-08-29  
상태: `POSITIVE_COMPILER_AND_PARAMETER_SHARING_EVIDENCE__NO_PREDICTIVE_STATE_YET`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_48
```

## 이번 검색문

새 상태기계 이름을 더 찾지 않고 다음 남은 열린 조건만 조사했다.

```text
canonical Hangul decomposition이 자연 한국어에서
동일 예산의 whole-syllable 또는 무작위 동형부호보다
predictive law/parameter complexity를 실제로 줄이는가?
```

## 확인된 양성

EACL 2023의 three-hot Korean character modeling은 음절을 초·중·종 representation으로
분해해 syllable-level sequence length를 유지하면서 embedding/decoder parameter를
`11.4M -> 36K`로 `99.6%` 줄였고, 보고된 번역 품질 손실이 없었다.

근거: https://aclanthology.org/2023.eacl-main.172/

다른 연구도 자모 decomposition이 Korean dependency parsing의 lexical sparsity를 줄이고
강한 lexical baseline보다 나았다고 보고했다.

근거: https://arxiv.org/abs/1707.06341

2026 SCRIPT도 Hangul subcharacter composition을 기존 PLM에 넣어 여러 한국어 과제에서
개선했다고 보고한다.

근거: https://aclanthology.org/2026.findings-acl.104.pdf

## 성공원인 판정

이 문헌들이 지지하는 범위는 다음이다.

```text
맞음:
  Hangul 조립구조는 output/input parameter sharing과 OOV 조립에 실용적이다.
  whole-syllable lookup보다 훨씬 작은 조립 interface를 만들 수 있다.

미확인:
  canonical 자모관계가 무작위 frequency-matched code보다 비국소 의미관계를 더 짧게 만든다.
  자모 구조만으로 address/query가 자생한다.
  무벡터 predictor가 Transformer보다 BPC가 좋다.
```

## 필요한 대조가 없는 이유

1. EACL three-hot의 body는 Transformer이고 입력도 `B x S x 3` embedding으로 들어간다.
2. 비교는 whole syllable/jamo parameterization이지 같은 길이·빈도·용량의 SHUFFLE code가 아니다.
3. 보고된 핵심은 parameter 절감과 번역 품질 유지이며 autoregressive natural BPC의
   nonlocal state 귀속이 아니다.
4. SCRIPT는 dense embedding, cross-attention, pretrained Transformer를 사용한다.
5. 조립 decoder의 성공은 이미 GLIM-C의 legal execution·joint output 성공원인과 일치한다.
   이것을 GLIM-P 의미기억 증거로 확대하면 안 된다.

## 근본 구조·형식·공학 카드

```text
근본 구조:
  초·중·종 조립 공유와 unseen syllable 구성은 외부 연구에서도 양성이다.

형식 계약:
  reversible decomposition, syllable-level joint decoding, legal composition이 핵심이다.

공학 경로:
  embedding/output parameter와 sequence expansion을 크게 줄일 수 있다.
  predictor body의 state/memory/throughput 우위는 별도 문제다.

generic 부분:
  Transformer/embedding/cross-attention이 장거리 예측을 소유한다.

GLIM 고유분:
  compiler와 factorized legal I/O의 작은 parameterization은 지지된다.
  비국소 predictive relation은 지지되지 않는다.
```

## 판정

`POSITIVE_SUCCESS_CAUSE_REINFORCED__NOT_A_NEW_STATE_HYPOTHESIS`.

새로 얻은 것은 GLIM-C와 parameter-sharing의 외부 양성 근거다. 다음 후보는 이 강점을
반드시 보존하되, 같은 fixed phase/forest를 재튜닝하지 않고 **runtime relation state의
새 불변량**을 따로 제시해야 한다.

