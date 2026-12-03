# GLIM4 LCC 단일실험 후 전체감사

작성일: 2026-08-26  
판정: `PROMOTE_LCC__EXACT_STORAGE_AND_REINVESTMENT_PASS`

## 1. 봉인 결과

단일 자연실험 verdict는 `LCC_ONE_EXPERIMENT_PASS`이며 사전등록 gate 12/12를 통과했다.

| 항목 | 결과 | 판정 |
|---|---:|---|
| 40M 원본 checkpoint | `737,155,368 B` | 기준 |
| 40M exact LCC | `309,835,699 B` | `0.4203x`, 약 `2.38배` 축소 |
| 40M 원본↔LCC validation 최대오차 | `0` | exact |
| 100M TRUE LCC | `504,176,539 B` | 40M 원본보다 `31.6%` 작음 |
| fresh-tail 40M TRUE | `3.612603 BPC` | 기준 |
| fresh-tail 100M TRUE | `3.492630 BPC` | `+0.119972`, CI `[+0.078328,+0.165723]` |
| 100M SHUFFLE | `3.577879 BPC` | TRUE가 `+0.085248`, CI 하한 `+0.020939` |
| 100M TOKEN | `3.599915 BPC` | TRUE가 `+0.107285`, CI 하한 `+0.038520` |
| raw-stream p50 latency ratio | `0.9583x` | 약 `4.2%` 빠름, 대격차 아님 |
| raw-stream p95 latency ratio | `0.8904x` | safety 통과 |

legal normalization 최대오차는 `2.14e-14` 이하, target outside `0`, strict load와 모든
count/overflow decode가 exact였다.

## 2. 성공원인의 근본 분해

### exact storage 성공

기존 GLIM4-01 학습기는 처음 본 order64 context도 hash row로 저장했다. 그러나 봉인 조회식은
최종 `zero+one>=2`일 때만 그 row를 읽는다. 따라서 count=1 row는 checkpoint에 있지만
어떤 추론에도 참여하지 않는 **죽은 상태**였다.

- 40M dead row: `44.83975%`
- 100M dead row: `43.81770%`

이를 학습 뒤 삭제하고 live count를 uint16+exact overflow sidecar로 바꾼 것이 성공의 전부다.
확률모형이나 smoothing을 바꾸지 않았으므로 BPC 오차 0은 우연이 아니라 불변량의 결과다.

### 재투자 성공

100M uncompressed table은 기존 추정 약 `2.13 GiB`라 40M checkpoint보다 컸다. LCC는 100M
live state를 `504.2MB`에 넣어 기존 40M의 `737.2MB` 예산 안으로 되돌렸다. 절약분을 더 많은
관측 context에 재투자한 결과 fresh-tail BPC가 `0.119972` 좋아졌다.

이는 새 예측법의 이득이 아니라 **같은 예측법에 더 많은 유효 증거를 같은 저장예산으로
넣은 이득**이다. 이 구분을 흐리면 틀리다.

### GLIM 소유분

dead-row 제거와 uint16 packing 자체는 일반 count table에도 적용 가능하다. 이것을 GLIM 고유
발명이라고 부르면 틀리다.

GLIM 소유분은 같은 100M, 같은 table bits, 같은 exact LCC format에서 canonical TRUE가
frequency-matched SHUFFLE과 TOKEN을 각각 `0.085248/0.107285 BPC` 이긴 부분이다. 즉:

```text
generic 소유: exact live-row compaction
GLIM 소유: compact budget 안에서 canonical executable code가 만드는 더 좋은 확률구조
최종 알고리즘: 두 층의 결합
```

SHUFFLE/TOKEN checkpoint가 TRUE보다 더 작았으므로 canonical GLIM이 row 수까지 줄였다는
주장은 반증됐다. TRUE의 소유권은 **저장량이 아니라 같은 compact 계열의 품질**이다.

## 3. 기본가설 방향성 점검

다음 가설은 강화됐다.

```text
GLIM의 효율은 의미를 비트가 공짜로 압축해서가 아니라,
실행형 program의 실제 조회 불변량을 compiler가 분석해 죽은 상태를 제거하고,
남은 예산을 유효 predictive evidence에 재투자하는 데서 생길 수 있다.
```

다음 가설은 여전히 틀리거나 미증명이다.

- GLIM code 자체가 장거리 의미정보를 추가한다: 틀림.
- canonical GLIM이 context state 수를 가장 작게 만든다: 이번 결과에서 틀림.
- LCC가 Transformer보다 작고 빠르다: 틀림.
- p50 latency·energy가 압도적으로 좋아졌다: 미달/미측정.

## 4. 전체 실패사와의 관계

1. 원 GLIM4-01은 40M에서 T2보다 좋았지만 737MB와 느린 투영 때문에 실용성이 없었다.
   LCC는 그중 **저장 빚**을 exact하게 2.38배 줄였지만 장거리·투영 병목은 남겼다.
2. order128/512/2048 context-tree는 새 상태를 더 넣고도 alpha 0으로 실패했다. LCC는 새
   상태를 추가하지 않고 기존 조회식이 절대 읽지 않는 상태를 지워 중복이 아니다.
3. CEPS와 program-logit 압축은 lexical probability를 버려 BPC가 악화했다. LCC는
   probability와 grammar projection을 한 비트도 바꾸지 않는다.
4. 678 head/tail 재투자는 33만 params에서 성공했지만 80만 params에서 효과가 축소됐다.
   LCC의 절약률은 실제 long-table dead-state 비율에서 나오며 40M과 100M 모두 약 44%로
   유지됐다.
5. GOPS는 GLIM form의 장거리 의미상태를 실패했다. LCC는 의미상태를 새로 주장하지 않고
   관측 count state의 exact compiler 최적화만 한다.
6. 기존 표 다이어트 제안은 희귀 row의 가치 추정이었다. LCC threshold 2는 튜닝값이 아니라
   조회 코드가 이미 정한 도달가능성 경계다.

## 5. 공학적 구조

```text
100M executable GLIM bitstream training
  -> order64 hash counts
  -> seal
  -> remove total=1 unreachable rows
  -> uint64 sorted keys
  -> uint16 zero/one
  -> exact uint32 overflow sidecar (TRUE 382 rows)
  -> order20 backoff unchanged
  -> exact legal grammar projection unchanged
```

40M strict checkpoint SHA256:
`bb5461430cbb15d30dd1854ebd225291045075e3c70d6f7e0ea312a2687c842a`

100M TRUE strict checkpoint SHA256:
`dcd164bb0776096b951f6256eec9f2fdbf7c8a875c56a8bdfaab9071a020caec`

코드 SHA256:
`a093fbe514e6bd18519c17a4bf06dc10df32a3521dcbffd22159d46cbc61130c`

## 6. 승격 경계

승격:

- executable GLIM order20/64 count model의 exact post-training compiler
- 40M 동일품질 checkpoint `2.38배` 축소
- 기존 40M 저장예산보다 작은 100M 모델
- 저장 절약 재투자 `+0.119972 BPC`
- 100M canonical ownership vs SHUFFLE/TOKEN

미승격:

- Transformer/RWKV/xLSTM 우위
- 일반 neural predictive-state 압축
- 장거리 문맥 해결
- character legal projection 속도 해결
- GPU/CPU energy 우위
- 일반 count-table compaction 자체의 GLIM 독점성

T64 checkpoint 약 41.9MB와 비교하면 100M TRUE LCC도 약 12배 크다. 따라서 LCC는 새 목표의
저장·재투자 문을 통과했지만 “트랜스포머 참수”는 아니다. 왕관은 아직 창고에 있다.

## 7. 다음 실험 판정

이번 목표의 사전문은 충족했으므로 LCC 인접 실험은 열지 않는다. uint8, delta key, threshold,
table order 변경은 새 자연실험 근거가 아니다. 다음 목표를 열 경우 남은 독립 병목은
`sorted 64-bit key 자체`와 `11,185-way exact projection latency`이며, 새 불변량을 먼저
구성해야 한다.

## 근거

- `GLIM4_EFFICIENCY_MEASUREMENT_CONTRACT_2026-08-26.md`
- `GLIM4_LCC_THEORY_AND_GATE_2026-08-26.md`
- `GLIM4_LCC_TRAIN_ONLY_CAPACITY_100M_20260826.json`
- `GLIM4_LCC_ONE_EXPERIMENT_CONTRACT_2026-08-26.md`
- `GLIM4_LCC_EXACT_GATE_20260826.json`
- `GLIM4_LCC_ONE_EXPERIMENT_100M_20260826.json`
- `GLIM4_01_TRANSFORMER_MATCHED_SCALING_판정.md`
- `GLIM4_01_RAW_CONTEXT_TREE_MIXER_10M.json`
- `GLIM4_01_CEPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_GOPS_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`

