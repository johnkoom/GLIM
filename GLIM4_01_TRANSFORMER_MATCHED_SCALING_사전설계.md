# GLIM4-01 대 Transformer 스케일링 사전설계

## 질문

GLIM4-01의 다점 개선이 동일 자연어 자료에서 표준 causal Transformer보다 좋은
표본효율 또는 스케일 기울기로 이어지는가?

## 봉인 계약

- corpus/cache: `glim_61_corpus_cache_50m.npz`
- train: cache `train`의 앞 40,000,000자, 각 문자는 최대 한 번 target으로 노출
- validation: cache `val`의 앞 200,000자
- scale: 100K, 400K, 1M, 2M, 4M, 10M, 40M train-prefix
- primary metric: GLIM3-714와 동일한 linspace 1,024 위치의 next-character BPC
- final secondary metric: 전체 validation 위치의 next-character BPC
- output alphabet: GLIM4-01과 같은 합법 한글 11,172자 + special 13개
- external pretrained model/weight/embedding/teacher: 없음
- Transformer: causal pre-LN, D256, 6 layers, 8 heads, FF1024, tied embedding/head
- optimizer: AdamW, 한 번의 연속 corpus pass, target 4,096개/step, 100K warmup,
  cosine decay, dropout 0
- lane T64: 이전 64문자 사용. Transformer-native 비교
- lane T2: 이전 2문자 사용. GLIM4-01의 평균 64/31.56 ~= 2.03문자 horizon 통제
- seeds: 40101, 40102. 두 GPU를 교차 사용해 각 lane 2회
- checkpoint는 inference state만 저장하고 GLIM checkpoint와 byte 크기를 비교

## 판정

- Transformer 승: 두 seed 평균 primary BPC가 GLIM4-01보다 낮음.
- GLIM 승 후보: T64와 T2 모두에서 두 seed 평균이 GLIM4-01보다 낮고, final full
  validation에서도 방향이 같음. 그 경우에만 추가 compute/storage-matched 검증으로 승격.
- 한 seed 또는 한 scale point만으로 승리 주장 금지.
- BPC와 함께 parameter bytes, checkpoint bytes, train throughput, final inference
  throughput을 반드시 공개한다.

