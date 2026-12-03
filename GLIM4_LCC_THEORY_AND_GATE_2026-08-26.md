# GLIM4 Live Context Compaction 이론·gate

작성일: 2026-08-26  
후보: `LCC = Live Context Compaction`  
상태: `TRAIN_ONLY_GATE_BEFORE_NATURAL_EXPERIMENT`

## 발견한 정확 불변량

봉인 GLIM4-01 long-order 조회 코드는 해당 64-bit context의 최종 count 합이 `>=2`일 때만
long probability를 사용한다.

```text
if key exists and zero+one >= 2:
    use long probability
else:
    use order20 backoff
```

따라서 학습 완료 뒤 `zero+one=1`인 row는 key가 존재해도 모든 추론에서 무시된다. 이 row를
삭제하면 검색 실패 뒤 같은 order20 backoff로 가므로 확률은 수학적으로 동일하다. 학습 중
삭제하는 것이 아니라 **봉인 뒤 compaction**하는 것이 핵심이다.

## 40M 권위 checkpoint의 구조증거

- 전체 long rows: `45,538,162`
- count=1 dead rows: `20,419,198` (`44.83975%`)
- live rows: `25,118,964`
- live row 중 uint16 counter overflow: `30`
- 기존 checkpoint: `737,155,368 bytes`

dead row 제거 뒤 각 live row를 `uint64 key + uint16 zero + uint16 one`으로 저장하고 극소수
overflow만 uint32 sidecar에 두면 약 3.1e8 bytes다. 이는 근사·양자화가 아니라 exact format
변환이다.

## 왜 기존 실험 재탕이 아닌가

- order·smoothing·threshold를 바꾸지 않는다.
- rare context의 예측가치를 추정해 버리는 pruning이 아니다.
- 확률식이 이미 읽지 않는 row만 제거한다.
- CEPS/program-head 압축이 아니라 검증된 bitflow body의 무효 저장행 제거다.
- 678 head/tail 재투자와 달리 body context capacity 자체를 같은 저장예산에 재투자한다.

generic count table에도 가능한 compaction이므로 이것만으로 GLIM 소유권을 주장하지 않는다.
최종 소유권은 같은 packed format의 TRUE/SHUFFLE/TOKEN 100M 팔에서 판정한다.

## train-only gate

validation을 읽지 않고 100M TRUE table을 한 번 구축해 다음만 계산한다.

1. live row 수
2. exact uint16+overflow packed bytes
3. hash drop rate
4. 기존 40M uncompressed `737,155,368 bytes` 안에 들어가는지

다음을 모두 만족해야 자연시험을 연다.

```text
100M packed bytes <= 737,155,368
packed/reference ratio <= 0.90
hash drop rate < 0.01
dead rows are exactly total=1
```

실패하면 dtype·threshold·table bits를 바꾸지 않고 LCC를 종료한다.

## 통과 뒤 단일 자연실험

fresh validation tail과 봉인 위치를 한 번만 사용한다.

- TRUE/SHUFFLE/TOKEN: 동일 100M, table bits27, exact LCC format
- 기준: 40M uncompressed TRUE checkpoint
- primary quality: exact LCC와 uncompressed probability 오차 `<=1e-12`
- storage: 100M LCC가 40M uncompressed bytes 이하
- reinvestment: 100M TRUE가 40M TRUE보다 `>=0.05 BPC` 개선
- ownership: TRUE가 SHUFFLE/TOKEN보다 각각 `>=0.03 BPC`, paired CI 하한 양수
- benchmark: strict load, p50/p95, peak resident bytes, lookup 수 포함

한 문이라도 실패하면 count threshold나 packing layout을 바꿔 다시 시험하지 않는다.

## 주장 경계

LCC가 통과해도 Transformer 전체 우위나 energy 우위를 자동 주장하지 않는다. 증명 범위는
GLIM executable-bitflow table의 exact storage compaction과 고정 저장예산 재투자다.

