# GLIM4-A Direct Split-Rail Writer 1M→10M 사전등록

날짜: 2026-08-30  
상태: 실행 전 고정

## 성공원인 기반 가설

DSW는 정확했지만 `(key,target)` 결합 정렬을 위해 uint64 argsort index가 필요했다. target은
GLIM bit의 두 값 0/1뿐이므로 context key를 zero/one rail에 직접 emit하고 각 rail을 제자리
quicksort한 뒤 두 run count를 merge하면 target 배열과 argsort를 모두 없앨 수 있다.

## 고정 실행

1. 1M에서 DSW source의 모든 장부 배열과 byte-level 동치 확인
2. 통과할 때만 10M TRUE, 같은 code/seed/cache로 실행
3. 각 rail은 `np.ndarray.sort(kind='quicksort')`; rail length를 첫 pass에서 exact 계산
4. run count와 rail merge는 고정 Numba loop
5. GPU, hash table, post-result chunk/rail/sort tuning 0

## gate

- 1M: keys/count/overflow/short/global/codes/lengths 전부 DSW와 exact, peak RSS `<=0.60 GiB`
- 10M: long event conservation, drop 0, 기존 hash collision accounting exact
- 기존 hash live key 전부 존재, zero/one component non-decrease
- sorted unique, count>=2, overflow full-count exact, short/global exact
- 10M peak RSS `<=4 GiB`, elapsed `<=10분`

1M 실패 시 10M을 금지한다. 10M 통과 시 direct source를 SDTL로 한 번 변환한다. 이는 학습 Write
효율/정확성 실험이며 BPC·의미·Transformer 승리 주장이 아니다.
