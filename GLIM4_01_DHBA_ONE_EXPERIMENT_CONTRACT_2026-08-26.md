# GLIM4-01 DHBA 단일 실험 실행계약

작성일: 2026-08-26  
상태: `SEALED_BEFORE_NATURAL_RUN`

## 단일 후보

가변 GLIM 원시 비트를 합법 parser가 초성 19, 중성 21, 종성 28의 정확한
component event로 완성한다. 모델은 component를 벡터로 바꾸지 않고 다음 두 종류의
Boolean NFA node만 쓴다.

1. 문장 안에서 component `a`가 관측되었는가: 공유 start node 68개.
2. 과거 `a`가 켜진 상태에서 현재 글자의 component `b`가 도착했는가:
   선택된 `(a,b)` accept node.

accept node는 다음 합법 GLIM codeword의 63개 parser phase에 `-1/+1` 정수표를 낸다.
현재 `b` 자체도 global phase prior에 대한 `-1/+1` 정수표를 낸다. 합 `q`만 별도
calibration split의 정수 zero/one count로 확률화한다. 한 갈래만 합법인 trie node는
확률 1로 강제한다.

## 사전 고정값

- corpus: `glim_61_corpus_cache_50m.npz`
- train: `train[0:1_000_000]`
- calibration: `val[1_000_000:1_100_000]`
- test: `val[1_100_000:1_300_000]`
- sentence reset: `\n`, `!`, `.`, `?`를 읽은 직후
- component 수: `19 + 21 + 28 = 68`; 특수문자는 component를 만들지 않는다.
- 후보: 정확히 길이 2인 `(a,b)` 전부 `68^2`; 이 판에서 길이·후보를 늘리지 않는다.
- support: train 256 이상, calibration 64 이상.
- description cost: `ceil(log2(68^2)) + 63 = 76 bit`.
- 채택: calibration bit log-loss gain이 76 bit를 초과하는 후보를 gain 내림차순,
  `(a,b)` 오름차순 tie-break로 선택한다.
- node cap: 공유 node 68개를 포함해 `K=4096`; accept node 최대 4028개.
- smoothing: Jeffreys `(one+0.5)/(zero+one+1)`.
- CI: 정렬된 test 문자 손실을 1,000자 block으로 묶은 mean의 정규근사 95% CI.
- TRUE, 빈도대 SHUFFLE, TOKEN은 같은 codeword/length multiset, 후보, 비용, K를 쓴다.
- persistence 파괴 대조는 과거 union 대신 직전 한 글자의 component만 보존한다.
- 외부 model, weight, embedding, teacher, test selection은 0.

## 한 번의 실행 순서

1. 무작위 synthetic 4,096 step에서 scalar NFA와 packed NFA의 활성 node, vote,
   calibrated probability mismatch가 모두 0인지 검사한다.
2. 위 고정 split으로 TRUE/SHUFFLE/TOKEN과 persistence 파괴 대조를 한 번만 학습·평가한다.
3. 같은 split의 order64 bitflow와 grammar prior를 비교한다.
4. 결과를 저장한 뒤 GLIM 전체 실패사와 종합판정한다. 결과를 본 뒤 같은 후보의
   threshold, 길이, reset, K를 바꾼 재실험은 금지한다.

## 성공문

- exact mismatch `0`, finite, legal mass error `<=1e-9`.
- logical runtime state `<=4096 bit + finite parser`; row, pointer, event window `0`.
- TRUE legal BPC가 order64보다 나빠도 차이 `<=0.10`.
- SHUFFLE-TRUE와 TOKEN-TRUE가 각각 `>=0.10 BPC`, 각 CI95 하한 `>0`.
- persistence 파괴-TRUE가 `>=0.05 BPC`, CI95 하한 `>0`.
- TRUE 봉인모델 `<=8 MiB`, 그리고 737,155,368-byte order64 sparse checkpoint보다
  실제 파일크기가 `>=100x` 작다.

하나라도 실패하면 DHBA-2component 판은 기각하고, 수치 미세조정 없이 전체 실패사로
돌아가 다음 구조 가설을 하나만 세운다.
