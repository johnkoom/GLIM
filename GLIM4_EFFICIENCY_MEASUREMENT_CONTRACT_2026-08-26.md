# GLIM4 효율 목표 측정계약

작성일: 2026-08-26  
상태: `SEALED_BEFORE_NEW_NATURAL_EXPERIMENT`

## 봉인 경계

- GOPC open-world 산출물은 완료본으로 봉인하고 수정·재실험하지 않는다.
- 효율 목표는 GLIM program/predictive-state의 **동일 품질**을 먼저 증명해야 한다.
- BPC 손실을 저장량 절감으로 포장하거나 이론 MAC만으로 energy 우위를 주장하지 않는다.
- 후보 하나의 train-only 구조 gate 뒤 자연 validation은 정확히 한 번만 연다.

## 동일품질 정의

같은 corpus, vocabulary, legal projection, 평가 위치에서 다음을 모두 만족해야 한다.

```text
compressed BPC - authoritative uncompressed BPC <= 1e-10
strict reload probability max error <= 1e-12
legal normalization max error <= 1e-9
```

근사압축 후보라면 별도 계약이 필요하며 현재 후보에는 허용하지 않는다.

## 큰 효율 우위 문턱

아래 중 최소 하나와 안전문을 모두 통과해야 한다.

1. checkpoint bytes `<= 0.50x`
2. 동일 batch·동일 장치 p50 inference latency `<= 0.70x`
3. 동일 출력 수의 측정 energy proxy `<= 0.50x`

안전문:

- peak resident memory가 기준보다 커지지 않는다.
- p95 latency가 기준의 `1.05x`를 넘지 않는다.
- preprocessing·decompression 시간을 측정에서 빼지 않는다.
- 같은 장치에서 warmup 뒤 최소 7회 교차순서 측정한다.

## 재투자 성능 문턱

절약된 실제 checkpoint 예산 안에서 더 큰 train coverage/state를 넣은 모델이:

```text
authoritative baseline 대비 >= 0.05 BPC 개선
TRUE가 frequency-matched SHUFFLE 대비 >= 0.03 BPC 우수
TRUE가 TOKEN 대비 >= 0.03 BPC 우수
모든 paired CI95 lower > 0
```

를 만족해야 GLIM 고유 재투자로 인정한다.

## 비용 분해 원칙

- head/input 절약과 body 절약을 합산하지 않고 각각 기록한다.
- body가 동일하면 GLIM 소유 효율의 상한은 program boundary 비용뿐이다.
- generic pruning·quantization·compression은 TRUE/SHUFFLE/TOKEN 모두에 적용한다.
- canonical TRUE가 같은 format·예산에서 더 좋은 품질이나 더 작은 live state를 보여야
  GLIM 소유분이다.

## 반증 뒤 규칙

실패 뒤 count threshold, block size, dtype, table order를 바꿔 자연시험하지 않는다.
기본가설·GLIM 공학구조·전체 실패사를 다시 감사한 뒤 새 불변량이 있을 때만 다음 후보를 연다.

