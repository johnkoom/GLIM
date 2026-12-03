# GLIM4-B/SLL 1M 사전등록

날짜: 2026-08-30  
상태: `LOCKED__AUTONOMOUS_EXECUTION_AUTHORIZED`

## 고정 입력

- cache: `GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz`
- cache SHA-256: `ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015`
- train: cache 앞 `1,000,000` characters
- validation: cache validation의 마지막 `200,000` characters
- ELCC result SHA-256: `3d4a420740c57d040832dd385d27ff66ebf3f744e69320789c6f07ed03669e12`
- seed: `183101`
- GPU: 사용 금지
- 외부 model/weight/embedding/teacher: 사용 금지

ELCC TRUE/SHUFFLE/TOKEN arm directory의 manifest와 모든 `.npy` SHA를 다시 검사하고 같은 배열만
mmap으로 읽는다. 장부 재학습이나 table bits·count threshold 수정은 없다.

## 고정 표본

```text
calibration positions = unique(linspace(128,  99,999, 4,096))
test positions        = unique(linspace(100,128, 199,999, 8,192))
```

두 집합은 겹치지 않는다. calibration은 support-bin expert evidence에만 쓰며 모든 test metric은
봉인된 뒤 계산한다.

## 고정 구조학습기

arm별 token code를 legal GLIM code index로 역매핑한다. Hangul index는 Unicode 조합식대로
`C in 19`, `J in 21`, `T in 28`로 나누고 special은 `13`개를 유지한다.

다음 uint32 배열만 허용한다.

```text
kind_counts    [41, 2]
cho_counts     [41, 19]
jung_counts    [34, 19, 21]
jong_counts    [41, 19, 21, 28]
special_counts [41, 13]
```

총 raw state는 정확히 `1,892,048 bytes`다. 모든 categorical probability는 KT `+1/2`를 쓴다.
lower-order interpolation, temperature, pruning, learned split, 추가 lag는 금지한다.

## support와 결합

문자 시작 직전 rolling 64-bit key의 exact ledger count 합으로 다음 다섯 구간을 쓴다.

```text
B0 = miss / support 0
B1 = support 2..3
B2 = support 4..7
B3 = support 8..15
B4 = support >=16
```

LCC compaction 때문에 support 1 row는 존재하지 않아야 한다. 각 bin의 두 expert log evidence는
`log(1/2)`에서 시작해 calibration target probability의 natural log를 순서대로 더한다. 비어 있는 bin은
`w=1/2`다. test에서는 weight를 고정하고 정답으로 갱신하지 않는다.

## 여섯 메커니즘

- `State`: fixed S arrays + mmap ELCC L arrays + 5x2 evidence scalars.
- `Write`: train transition counts; calibration evidence; test write 없음.
- `Compose`: support-bin convex mixture `wP_L+(1-w)P_S`.
- `Read`: fixed-array structural lookup + sorted exact key lookup.
- `Credit`: KT count와 heldout calibration likelihood.
- `LegalOutput`: 11,172 Hangul + 13 special의 normalized GLIM code distribution.

## primary gate

다음을 전부 만족해야 `PASS_GLIM4_B_SLL_1M`이다.

1. cache/result/manifest/array SHA 일치.
2. 모든 arm의 code pair가 legal language 안에 있고 tuple multiset이 일치.
3. structural distribution의 모든 601 valid previous structural states
   `(588 Hangul J/T combinations + 13 specials)` normalization error `<=1e-12`.
4. probability finite, positive, target outside count `0`.
5. 기존 A selected 1,024 위치 projected BPC 재현오차 `<=1e-12`.
6. `best_parent_TRUE - SLL_TRUE >=0.01 BPC`, paired bootstrap CI95 하한 `>0`.
7. `SLL_SHUFFLE - SLL_TRUE >=0.03 BPC`, paired CI95 하한 `>0`.
8. `SLL_TOKEN - SLL_TRUE >=0.03 BPC`, paired CI95 하한 `>0`.
9. fixed learner bytes `<=2,000,000`.
10. TRUE total deployed state `<=1.06 * TRUE ELCC deployed bytes`.
11. GPU 사용 `false`, 외부 model/weight/embedding/teacher `false`.

paired bootstrap은 고정 seed에서 5,000회 sample resampling한다. parent는 test mean BPC가 낮은 쪽을
test 결과를 보기 전에 선택할 수 없으므로 비교값은 위치별 `min(mean(L),mean(S))` parent 하나를 고른 뒤
그 parent loss와 SLL loss의 paired CI로 계산한다.

## 중단선

- scientific gate 하나라도 실패: `KILL_GLIM4_B_SLL_1M`; 10M·노브 수정·인접 재시험 금지.
- infrastructure/parity 오류: 결과 해석 금지, 원인만 고쳐 같은 사전등록을 재실행 가능.
- 통과: 같은 정의를 바꾸지 않고 10M 사전등록으로 진행.

## 산출물

- `GLIM4_B_SLL_1M_LOCAL.py`
- `GLIM4_B_SLL_1M_STATE_20260830.npz`
- `GLIM4_B_SLL_1M_RESULT_20260830.json`
- `GLIM4_B_SLL_1M_VERDICT_2026-08-30.md`
