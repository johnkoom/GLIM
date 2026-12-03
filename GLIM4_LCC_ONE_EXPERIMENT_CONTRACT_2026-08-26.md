# GLIM4 LCC 단일 자연실험 계약

작성일: 2026-08-26  
상태: `SEALED__ONE_NATURAL_EXPERIMENT_AFTER_EXACT_GATE`

## train-only gate 결과

`GLIM4_LCC_TRAIN_ONLY_CAPACITY_100M_20260826.json`

- verdict: `LCC_TRAIN_ONLY_CAPACITY_PASS`
- 100M active rows: `73,535,048`
- total>=2 live rows: `41,313,682`
- total=1 dead row rate: `43.817699%`
- exact packed projection: `504,173,777 bytes`
- 40M uncompressed 기준 비율: `0.683945`
- validation value read: `0`

따라서 100M live state가 기존 40M checkpoint `737,155,368 bytes` 안에 들어간다는 구조문을
통과했다.

## 후보 하나

`LCC = Live Context Compaction`

학습 완료 뒤 long count 합이 1인 row를 삭제한다. 남은 row는 uint64 key, uint16 zero/one,
uint16 overflow만 exact uint32 sidecar로 저장한다. probability 식, order20 backoff, grammar
projection은 바꾸지 않는다.

## 봉인 데이터

- cache: `GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz`
- train: 앞 `100,000,000` characters
- fresh validation: cache validation의 마지막 `200,000` characters
- quality positions: fresh validation 내부 unique linspace `1,024`
- benchmark stream: 같은 fresh validation 전체
- table bits: `27`
- control seed: `713101`
- arms: canonical `TRUE`, frequency-binned `SHUFFLE`, global `TOKEN`
- external pretrained model/weight/embedding/teacher: 없음

## exact engineering gate

자연 loss를 계산하기 전에 같은 최종 코드의 `--audit-only`가 다음을 모두 통과해야 한다.

1. 40M dead rows가 전부 total=1
2. 모든 live uint16/overflow decode가 원본 count와 exact 일치
3. sorted key strictness와 sidecar completeness
4. synthetic stream의 packed/unpacked raw loss 오차 `<=1e-12`
5. packed strict-load key/dtype/shape 계약

실패하면 자연실험을 열지 않는다.

## 단일 자연실험 산출물

- 40M TRUE exact packed checkpoint 1개
- 100M TRUE/SHUFFLE/TOKEN exact packed checkpoint 각 1개
- 결과 JSON 1개

모든 팔은 한 실행 안에서 순차 구축·평가한다. 결과를 본 뒤 어떤 팔도 다시 만들지 않는다.

## 자연 게이트

### exact quality

- 40M packed/uncompressed raw-stream loss 오차 `<=1e-12`
- strict-load probability/count exact audit 통과
- legal normalization error `<=1e-9`

### storage

- 40M packed bytes `<=0.50 * 40M uncompressed bytes`
- 100M TRUE packed bytes `<=40M uncompressed bytes`

### 재투자

- fresh-tail projected BPC에서 `40M TRUE - 100M TRUE >=0.05`
- paired bootstrap CI95 lower `>0`

### GLIM ownership

- `SHUFFLE - TRUE >=0.03 BPC`, paired CI95 lower `>0`
- `TOKEN - TRUE >=0.03 BPC`, paired CI95 lower `>0`

### latency safety

- 같은 CPU process, 같은 full raw-bit stream, warmup 포함 교차순서 7회
- packed p50 `<=0.70x`이면 latency 우위도 인정
- storage 우위만 통과하는 경우에도 packed p95가 uncompressed `1.05x`를 넘으면 전체 후보 실패
- packing/decompression 시간은 checkpoint load와 resident-byte 항목에 별도 공개한다.

## 반증 뒤 금지

threshold 2는 조회식이 정한 exact 값이므로 바꾸지 않는다. 실패 뒤 uint8, delta key,
table bits, validation 위치, control seed를 바꿔 재시험하지 않는다. 전체 기본가설과 실패사를
감사한 뒤 다른 불변량이 있을 때만 다음 후보를 연다.

## 주장 경계

통과 범위는 executable GLIM bitflow table의 exact compaction 및 같은 저장예산의 40M→100M
재투자다. Transformer 전체, GPU energy, 일반 count-table 발명 소유권은 주장하지 않는다.

