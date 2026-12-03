# GLIM4-02 GTRS 단일 mechanism gate 계약

작성일: 2026-08-27  
실험번호: `GTRS-ONE`  
허용장치: CPU만

## 고정 질문

실행형 GLIM58 bit 순서가 이미 저장된 주소-내용 관계의 내용축을 합법 component
순열로 운반할 때, 미관측 한글 프로그램 합성·결속·연산순서를 동시에 보존하는가?

## 봉인 설정

- seed: `40202701`
- key parity width: `512`
- bindings/episode: `4`
- seen-only episodes: `512`
- unseen-only episodes: `1024`
- operations/episode: `3..6`
- output temperature: `8.0`
- legal output: `19 x 21 x 28 = 11,172` 한글 공동분포
- 외부 pretrained model/weight/embedding/teacher: 없음
- generator 학습·LR·epoch·폭 탐색: 없음

## train/test 분리

- TOKEN control의 dictionary에는 `cho < 10 and jung < 11 and jong < 14`인 operation
  syllable의 정확한 composite action만 넣는다.
- 미관측 시험은 그 집합 밖의 operation syllable만 사용한다.
- TRUE는 character table을 저장하지 않고 각 operation syllable의 raw GLIM58 사건을
  순서대로 합성한다.
- SHUFFLE은 11,172 raw GLIM58 codeword의 동일 multiset을 전부 순열한다.

## 팔

1. `TRUE`: canonical raw GLIM58 ordered transport.
2. `SHUFFLE`: 동일 codeword multiset, character-code 대응만 전부 이동.
3. `TOKEN`: seen dictionary exact, unseen identity fallback.
4. `NO_TRANSPORT`: write/read만 하고 관계축 운반 없음.
5. `ORDER_SWAP`: state action의 첫 noncommuting 인접 operation 둘만 교환.
6. `RESET`: query 전에 관계행렬 0.
7. `ADDRESS_PERMUTE`: 다른 저장주소로 질의.
8. `CONTENT_PERMUTE`: 주소 사이의 저장내용을 순환치환.

모든 팔은 같은 episode, key width, 관계행렬 크기, readout, legal joint decoder를 쓴다.

## exact audit

- GLIM58 11,172개 unique·roundtrip.
- SHUFFLE bijection, moved rate 1, codeword multiset exact.
- 사건작용은 component별 순열이고 역이 존재.
- generator family에 실제 noncommuting pair 존재.
- TRUE/controls의 state bytes 동일.
- 모든 probability finite, legal mass error `<= 1e-12`.

## 사전 성능문

- TRUE unseen character accuracy `>= 0.98`.
- TRUE unseen BPC `<= 0.25`.
- TOKEN seen accuracy `>= 0.98`.
- TOKEN unseen accuracy `<= 0.50`.
- SHUFFLE, NO_TRANSPORT unseen accuracy 각각 `<= 0.50`.
- ORDER_SWAP, ADDRESS_PERMUTE, CONTENT_PERMUTE accuracy가 TRUE보다 각각 `>= 0.40p`
  낮아야 한다.
- RESET unseen BPC가 TRUE보다 `>= 5.0` 높아야 한다.

하나라도 실패하면 다음 학습판을 금지한다. 통과해도 인정범위는 합성 mechanism과
open-world GLIM compiler 소유분뿐이다.

## 산출물

- code: `GLIM4_02_GTRS_ONE_MECHANISM_LOCAL.py`
- result: `GLIM4_02_GTRS_ONE_MECHANISM_RESULT_2026-08-27.json`
- post audit: `GLIM4_02_GTRS_POST_MECHANISM_WHOLE_HISTORY_AUDIT_2026-08-27.md`

