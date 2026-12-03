# GLIM4-P 연속 이론탐색 11차 — canonical code 대 random code 감사

작성일: 2026-08-29  
상태: `CANONICAL_CODE_SEMANTIC_SHORTCUT_UNSUPPORTED__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_11
```

## 질문

10차에서 남긴 유일한 열린 문을 직접 검사했다.

```text
canonical subcharacter code가 matched random/flat code보다
자연 예측법칙을 더 작게 만드는 직접 사례가 있는가?
```

## 한국어 SCRIPT가 실제로 보인 것

SCRIPT는 자모 구조를 GRU, convolution, cross-attention으로 압축해 기존 PLM embedding에
주입한다. KoGPT2-base KoBEST 평균에서 자모 구조판은 `73.85`, Stroke `72.36`, BTS
`71.97`, generic attention compression `72.01`, linear compression `69.30`이었다.

이것은 `자모 경계와 조립 순서가 형태통사 보조특징으로 유용하다`는 양성 증거다. 그러나

1. random/shuffled code 대조가 없다.
2. subcharacter-only 의미기관이 아니라 pretrained semantic embedding과 Transformer가 본체다.
3. 논문 자체도 character-level base에서는 SCRIPT가 `-0.65%p`로 해로웠다고 보고한다.
4. next-symbol BPC, 작은 predictive circuit, direct bit lineage를 측정하지 않았다.

따라서 GLIM-P의 양성 근거가 아니라 GLIM-C/형태 보조층의 근거다.

근거: https://arxiv.org/html/2604.12377

## 직접 random control이 있는 중국어 SubChar 결과

TACL 2023 SubChar 연구는 동일 6-layer BERT 조건에서 언어정보가 없는 Byte와 RandomIndex를
명시적 대조군으로 넣었다.

| encoding | 7개 NLU 평균 |
|---|---:|
| Pinyin | 70.16 |
| Zhengma | 70.09 |
| Wubi | 69.90 |
| Stroke | 69.33 |
| Byte | 69.65 |
| RandomIndex | 69.95 |

논문의 결론도 encoding 간 차이가 작고, 언어적 encoding은 표준 downstream 성능에 필수
아닐 수 있다는 것이다. 특히 `RandomIndex > Stroke`라서 세밀한 자형 분해 자체를 의미
예측 shortcut으로 해석할 수 없다. 효율과 typo robustness는 별도 이득이다.

근거: https://aclanthology.org/2023.tacl-1.28.pdf

## GLIM 로컬 증거와 결합한 판정

```text
SCRIPT:
  자모 구조는 pretrained vector semantics에 붙인 형태 보조특징으로 양성.

SubChar random control:
  표준 의미성능에서 linguistic code와 random code 차이는 작음.

GLIM local controls:
  reusable canonical unique law mass = 0.002122 choice-BPC.
  macro TRUE는 TOKEN보다 0.387586 BPC 열세.
  word-program canonical ownership = 0.0505%p.
```

세 근거는 같은 경계를 가리킨다. canonical 글자 구조는 합법 조립, 형태변이, 압축에는
실재하는 이점이 있지만 일반 문맥 의미관계를 자동으로 제공하지 않는다.

## 실패계보 봉인

다음 후보는 새 이름으로 다시 열지 않는다.

- 획/자모/GLIM Hamming을 semantic address로 사용하는 모델.
- canonical code가 random code보다 의미를 더 담는다고 가정하는 모델.
- pretrained/dense predictor의 이득을 GLIM-P의 direct-bit 이득으로 계산하는 모델.
- stroke보다 자모가 낫다는 결과를 GLIM 58-bit stroke program의 우위로 뒤집어 인용하는 모델.

## 다음 비동형 연구문

encoding에서 의미 shortcut을 찾는 길은 닫혔다. 다음 탐색은 입력 부호가 아니라 다음을 묻는다.

```text
문자 identity를 잃지 않는 raw GLIM literal lineage를 유지하면서,
generic natural prediction의 상태를 corpus-growing ledger나 dense point로 만들지 않고,
과거 사건의 write-read-credit를 동일한 학습 객체로 묶는 계산 원리가 있는가?
```

right-congruence/CSSR, Boolean RNN, pointer, proof DAG, recurrent PC는 이미 닫혔으므로 같은
계열의 폭·상태수·규칙수를 바꾸지 않는다.

