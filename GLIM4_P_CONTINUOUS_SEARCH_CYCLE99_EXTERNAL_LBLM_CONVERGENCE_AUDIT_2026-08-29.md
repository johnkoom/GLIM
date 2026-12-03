# GLIM4-P 연속 이론탐색 99차 — 외부 LBLM 비트-native 수렴감사

작성일: 2026-08-29  
상태: `EXTERNAL_BIT_NATIVE_CONVERGENCE__SAME_LEDGER_PROGRAM_VECTOR_TRICHOTOMY`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
SOURCE_STATUS = PUBLIC_CODE_REPOSITORY__NOT_PEER_REVIEWED__NOT_LOCALLY_REPRODUCED
```

## 왜 조사했는가

LBLM은 tokenizer·embedding 없이 raw bit의 다음 bit를 예측하고, failure-driven primitive invention과
실데이터 압축을 함께 공개한 외부 프로젝트다. GLIM과 독립적으로 같은 벽을 넘었는지 보는
반례 후보로 감사했다.

## 공개 저장소가 보고한 양성

저장소의 자체 보고 기준으로 strong Rust model은 enwik8 100MB에서 `0.209 bits/bit`, 약 20.9MB
ideal coded size를 기록해 gzip, bzip2, PPMd보다 좋고 lpaq1 근처였다.

synthetic computation track에서는 다음을 보고한다.

```text
boundary-aware detector
anti-unified detect(P) template
count/parity/mod counter
Dyck-1 running counter
WAKE -> SLEEP -> BIND primitive reuse
```

이는 bitstream에서 detector·counter 같은 계산 primitive를 발명할 수 있다는 실제 구현 선례다.

## 실제 load-bearing 구조 환원

실데이터 strong model의 핵심은 다음이다.

```text
hashed high-order context rows
byte-match memory
content-addressable memory / Hamming lookup
online logistic context mixing
SSE/APM calibration
non-stationary counts
```

이는 GLIM 계보의 LCC·PAQ/CTW mixer·exact/hash ledger·CAM과 같은 상태대수다. 좋은 압축결과는
비트 자체가 새 의미상태를 만든 증거가 아니라 큰 문맥장부와 혼합기의 성과다.

primitive invention도 generative space가 손으로 공급돼 있으며, 저장소가 자율적인 space growth를
남은 open problem으로 명시한다. real-data primitive channel은 낮은 데이터에서 표본효율 신호가
있지만 데이터가 늘면 local order가 따라와 동률이 됐다고 보고한다.

## 가장 중요한 음성 대조

저장소의 자체 red-team 결과는 GLIM의 현재 병목과 일치한다.

```text
long-range no-copy test:
  match memory만 heldout에 도움, hand-crafted reservoir는 도움 없음

tiny learned recurrent state:
  noise floor는 넘지만 local orders와 동률까지만 도달

meaning/synonym wall:
  surface bit/char feature로 못 넘고 PPMI 또는 word2vec vector를 도입해 해결
```

즉 `raw bit -> 계산 primitive`는 가능하지만 `raw bit -> 일반 의미 equivalence`는 외부 프로젝트도
벡터 없이 해결하지 못했다.

## 여섯 메커니즘 감사

```text
State:       실데이터는 context/CAM ledger, synthetic은 hand-bounded primitive state
Write:       context row/count 또는 supplied generative primitive search
Compose:     mixer/primitive composition
Read:        Hamming/context vote 또는 learned computation output
Credit:      next-bit coding loss와 synthetic exact reward
LegalOutput: binary output은 성립, GLIM grammar는 없음
```

전체 표는 채워지지만 자연 의미관계에서 비동형 state가 없다.

## GLIM에 가져올 것과 버릴 것

```text
가져올 성공원인:
  address에 계산된 invariant를 쓰면 raw history 보관보다 일반화가 낫다.
  실패에서 primitive를 만들고 full-domain/scramble로 검증한다.
  large ledger와 작은 computation library를 분리한다.

가져오지 않을 것:
  hashed context mixer를 새 GLIM-P라고 재명명.
  supplied synthetic task 성공을 natural predicate birth로 확대.
  PPMI/word2vec 의미 해결을 무벡터 GLIM 의미해결로 계산.
```

WAKE-SLEEP-BIND/anti-unification을 RAPI에 붙이는 것도 Cycle20/83의 supplied search bias와 같다.
자연 event selector와 predicate scope가 없으므로 새 가설이 아니다.

## 판정

```text
맞음:
  bit-native 장부+혼합기는 실데이터에서 강한 압축기가 될 수 있다.
  작은 계산 primitive는 합성 과제에서 학습·재사용 가능하다.

틀림:
  이 결과가 장부 없는 일반 의미상태나 Transformer 승리를 입증한다.

미확인:
  GLIM canonical proper-part primitive가 자연 비국소 의미에서 matched control을 넘는다.
```

최종 상태는
`NO_NEW_GENERAL_STATE__EXTERNAL_PROJECT_REACHES_THE_SAME_NATURAL_MEANING_WALL`.

코드·학습·GPU는 열지 않는다. 이 프로젝트의 context order, hash size, mixer, primitive count를
재실험하지 않는다. 다음 탐색은 external bit-native systems 중 자연 의미의 no-copy generalization을
벡터·supplied schema 없이 실제로 통과한 경우만 본다.

## 외부 근거

- LBLM public repository and research log:
  https://github.com/NextTokens/lblm

## 내부 근거

- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE20_ANTI_UNIFICATION_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE21_CONTEXT_MIXER_REDUCTION_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE40_ADDRESS_BIRTH_TRILEMMA_2026-08-29.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE83_RAPI_LEDGER_QUERY_COST_AUDIT_2026-08-29.md`
