# GLIM4-A/FPE 100M train-only oracle 사전등록

날짜: 2026-08-30  
상태: `LOCKED__AWAITING_EXPLICIT_APPROVAL`

## 질문

64-bit KT posterior가 같은 rolling key의 order20 fallback KT posterior와 exact하게 같은 active row를
삭제하면, 예측오차 0으로 SDTL+RPPER 장부를 물질적으로 더 줄일 수 있는가?

## 고정 입력

- corpus cache SHA-256: `ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015`
- TRUE: `GLIM4_LCC_TRUE_100M_PACKED_20260826.npz`, SHA-256
  `dcd164bb0776096b951f6256eec9f2fdbf7c8a875c56a8bdfaab9071a020caec`
- SHUFFLE: `GLIM4_LCC_SHUFFLE_100M_PACKED_20260826.npz`, SHA-256
  `c695517b0909fcacc2e11e0b0c5695e0c241ade3f712897442c2c9511f5960a6`
- TOKEN: `GLIM4_LCC_TOKEN_100M_PACKED_20260826.npz`, SHA-256
  `59797d94a43a96bc8f01cdaba982f688a4bae4e0fc584ee6ea121709ae497554`
- TRUE current SDTL manifest SHA-256:
  `e7f18c5f2c3cf0eeb09f449fbdb0b975187a2b77df943425f03310455644033b`
- TRUE current RPPER source-order corrected total: `78,156,364 bytes`
- validation text·score·target는 읽지 않는다.
- GPU, 외부 model/weight/embedding/teacher 사용 금지.

## 고정 알고리즘

각 live 64-bit key `k`의 exact `(n0,n1)`과 `k & (2^20-1)`의 `(m0,m1)`을 읽는다.
다음 equality만 deletion mark로 쓴다.

```text
reduce(2*n1+1, 2*(n0+n1)+2)
  ==
reduce(2*m1+1, 2*(m0+m1)+2)
```

- float comparison 금지.
- count, support, phase, palette-rank threshold 금지.
- arm별 규칙·코드 분기 금지.
- equality가 아닌 near-equality 삭제 금지.
- 결과를 본 뒤 order20·prior·floor 변경 금지.

## 단계 1 — 세 arm oracle

세 arm에서 다음만 계산한다.

1. live rows, exact-equal rows, elimination rate.
2. 삭제 전후 선택된 posterior의 full-row algebraic parity.
3. current packed bytes에서 key+count가 제거되는 단순 상·하한.
4. TRUE - SHUFFLE/TOKEN elimination-rate 차이.

### oracle gate

다음을 전부 만족해야 TRUE artifact rebuild를 연다.

1. 세 arm source SHA와 array exact check 전부 통과.
2. 삭제된 모든 row의 rational equality 전수 통과.
3. TRUE eliminated rows `>=4,131,369` 즉 live의 `>=10%`.
4. TRUE 제거율이 SHUFFLE과 TOKEN의 평균보다 `>=1 percentage point` 크다.
5. overflow·finite·count conservation 오류 0.

3 또는 4가 실패하면 `GENERIC_SMALL_EXACT_REDUCTION` 또는 `CANONICAL_OWNERSHIP_FAIL`로 보존하고
artifact rebuild·threshold 수정·인접 재시험 없이 종료한다.

## 단계 2 — TRUE artifact rebuild

oracle gate를 통과할 때만 kept key로 Matrix-SBWT를 다시 만들고 동일 RPPER codec을 colex order로 재구축한다.

### artifact gate

1. 모든 kept address membership와 posterior exact.
2. 삭제된 address 65,536개 또는 전수에서 miss→order20 posterior exact.
3. absent address 65,536개 membership exact.
4. 삭제 전후 65,536 mixed query의 final probability bit-exact.
5. SDTL+RPPER+order20+prefix18 total `<=72,000,000 bytes`.
6. full address→posterior p95 `<=8us/query`.
7. peak RSS·elapsed·artifact SHA 전부 기록.

통과 판정은 `PASS_FPE_EXACT_100M__ZERO_PREDICTION_CHANGE`다. 이는 storage/Read PASS이며 BPC·의미·
Transformer 승리로 확대하지 않는다.

## 산출물 예정

- `GLIM4_A_FPE_100M_TRAIN_ONLY.py`
- `GLIM4_A_FPE_100M_TRAIN_ONLY_RESULT_20260830.json`
- `GLIM4_A_FPE_100M_TRAIN_ONLY_VERDICT_2026-08-30.md`
- gate 통과 시 `GLIM4_A_FPE_SDTL_RPPER_TRUE_100M_20260830/`
