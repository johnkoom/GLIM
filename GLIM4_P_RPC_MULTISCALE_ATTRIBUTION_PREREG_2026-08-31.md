# GLIM4-P/RPC 1M→100M 귀속·기울기 사전등록

날짜: 2026-08-31  
상태: `METRICS_LOCKED__NO_CODE_NO_RUN`

## 1. 목적

완성 RPC의 결과를 다음 세 질문으로 분리한다.

```text
Q1. corpus relation 장부가 일반예측 품질을 높이는가?
Q2. canonical GLIM C/J/T 실행이 matched 표현보다 OOV 품질 또는 총비용을 개선하는가?
Q3. 전체 RPC가 같은 raw corpus의 Transformer보다 작은 1M/10M/50M/100M에서 어떤 품질-비용 기울기를 보이는가?
```

Q1은 generic relation 알고리즘, Q2만 GLIM 소유권, Q3은 전체 시스템 실용성이다.

## 2. 고정 규모와 데이터

```text
train cache-symbol events: 1M, 10M, 50M, 100M prefix
validation: frozen 2M validation의 동일 고정 slice
character vocabulary: frozen 1,817
word boundary, max word length, relation reset: 모든 규모·arm 동일
```

validation target이나 큰 규모 결과를 보고 vocabulary, smoothing, row lane, code order를 바꾸지 않는다.
`<unk>`는 surface 문자열 길이 5가 아니라 cache symbol 한 사건으로 센다.

각 규모의 relation state와 character fallback은 모두 같은 `train[:N]`만 사용한다. 기존 40M fallback
checkpoint를 1M/10M에 붙이는 것은 데이터 규모 누출이므로 금지한다. validation은 `val[-200K:]` cold start로
고정하며, 다른 slice의 기존 Transformer 결과는 직접 비교하지 않는다.

## 3. 품질 arm

같은 adapter와 fallback `q`에서 relation Read만 바꾼다.

| arm | word distribution `pi` | 역할 |
|---|---|---|
| `U` | unigram+ESC | 관계 없는 기준 |
| `D1_ARITH` | 기존 arithmetic d1+unigram | 확인된 양성 기준 |
| `D1_LOG` | log-linear d1 | product 자체의 귀속 |
| `D1_D2_LOG` | log-linear d1+d2 | d2 고유 기여 |
| `JOINT2` | exact joint2 backoff | 저장비용을 포함한 상한 참고 |

104F transfer는 1M 재감사에서 unigram mixture보다 `-0.006486 BPC`였으므로 baseline에서 제외하고 optional
음성 재현 arm으로만 둔다.

## 4. 표현 arm

`DIRECT_WORD`, `TOKEN_LEX_CHAR`, `ARBITRARY_BINARY`, `JAMO_CJT`, `TRUE_GLIM`을 사용한다.

### fixed-q 실행 대조

모든 arm이 같은 표면 character distribution `q`와 같은 `pi`를 사용한다. 이 대조에서는 known-word 및
full surface likelihood가 수학적으로 같아야 하며, 차이는 구현 오류다. 비교대상은 bytes와 latency다.

### native-q 귀납편향 대조

각 표현이 자체 character/Jamo/bit fallback을 학습한다. 다음을 exact match한다.

```text
raw character observations
train prefix와 validation
maximum history information budget
update count
deployed bytes budget 또는 별도 budget curve
legal output support
```

이 대조의 차이는 OOV/rare fallback 품질로만 귀속한다. relation `pi`는 고정한다.

## 5. raw-character 점수

모든 validation raw character를 정확히 한 번 점수화한다.

```text
BPC_all = sum_t -log2 P(c_t|c_<t) / N_raw_char
```

표면 token membership으로 서로 겹치지 않게 분해한다.

1. train vocabulary에 있는 한글 word의 문자.
2. train vocabulary에 없는 한글 word의 문자.
3. 모든 비한글 문자와 separator.

각 subset은 `loss bits`, `character count`, `BPC`를 함께 보고하고 세 loss 합이 total loss와 `1e-9` 이내로
같아야 한다. latent known/ESC posterior로 사후 분할하지 않는다.

관계기여:

```text
Delta_relation = BPC_all(U) - BPC_all(D1_D2_LOG)
Delta_d1       = BPC_all(U) - BPC_all(D1_LOG)
Delta_d2       = BPC_all(D1_LOG) - BPC_all(D1_D2_LOG)
```

GLIM fallback 기여:

```text
Delta_GLIM_OOV = BPC_OOV(best matched native-q control) - BPC_OOV(TRUE_GLIM native-q)
```

known-word code 품질기여는 exact 모드에서 정의상 `0`이며 양성 항목으로 세지 않는다.

## 6. 저장 회계

각 arm·규모에서 다음 bytes를 실파일 길이와 load 후 메모리로 분리한다.

```text
relation key
relation row index
relation target gaps
relation count payload
lexicon surface strings
code/tree topology
prefix/range index
character fallback checkpoint
scalar parameters
metadata/header/checksum
temporary build files
peak build RSS
peak inference working set
total deployed bytes
```

`파라미터가 작다`와 `전체 모델이 작다`를 같은 주장으로 쓰지 않는다.

## 7. 시간·전력 회계

동일 장비, cold/warm을 분리하고 최소 5회 반복의 median과 p95를 기록한다.

```text
corpus scan/build/compile/load time
word-onset relation Read p50/p95
raw-character scoring chars/s
generation chars/s and first-character latency
CPU peak RSS / GPU peak VRAM
available device energy or average power * elapsed
```

CPU energy counter가 장비에서 제공되지 않으면 `미측정`으로 쓰며 TDP로 대체하지 않는다.

## 8. 기울기

네 raw point와 인접구간을 모두 보존한다.

```text
quality slope = OLS(BPC_all ~ log10(train_characters))
storage exponent = OLS(log(total_deployed_bytes) ~ log(train_characters))
build exponent = OLS(log(build_seconds) ~ log(train_characters))
memory exponent = OLS(log(peak_working_set) ~ log(train_characters))
```

1M→10M, 10M→50M, 50M→100M의 인접 slope도 보고한다. 한 점의 byte ratio를 scaling 우위로 부르지 않는다.

## 9. Transformer 대조

RPC full loop가 1M에서 correctness를 통과한 뒤에만 연다.

```text
동일 raw train/validation characters
동일 character support와 raw-character BPC
동일 장비에서 end-to-end train/build 및 inference
checkpoint+tokenizer+optimizer(학습시)+runtime working set 포함
각 규모의 실제 parameter count와 총 bytes 병기
```

TOKEN ledger 대조를 Transformer 대조로 대신하지 않는다. 기존 Transformer checkpoint가 있더라도 split,
scorer, hardware 측정이 다르면 품질 참고치로만 쓰고 시간·전력 비교는 다시 맞춘다.

## 10. 판정 규칙

```text
FATAL_IMPLEMENTATION:
  roundtrip/Compose/decode/mass/scored-count/representation-invariance 실패

LOCAL_POSITIVE 또는 LOCAL_NEGATIVE:
  relation quality, d2, fallback, storage, latency, power를 각각 판정

SCALE_CANDIDATE:
  correctness 통과 + Delta_relation > 0이 최소 3개 규모에서 재현
  + GLIM OOV 또는 total-cost 축 하나가 matched control보다 양성

FULL_GOAL_PASS:
  1M/10M/50M/100M 전체표 완성
  + GLIM 귀속 축과 Transformer 대비 실용 축이 각각 양성
```

한 규모의 TOKEN byte 열세나 한 부품의 음성을 전체 실패로 확대하지 않는다. 반대로 generic relation 품질을
GLIM 고유 성공으로 승격하지 않는다.
