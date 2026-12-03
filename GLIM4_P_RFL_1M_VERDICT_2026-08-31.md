# GLIM4-P/RFL 1M CPU 오라클 판정

날짜: 2026-08-31  
권위 사전등록: `GLIM4_P_CONTINUOUS_SEARCH_CYCLE336_RFL_GOAL_REVISION_AND_PREREG_2026-08-31.md`  
실행: 자연 1M CPU 오라클 정확히 1회, GPU 호출 0회, 재실행 0회

## 최종 판정

```text
SEALED_FAIL_BYTE_OWNERSHIP
10M·50M·100M 및 Transformer 비교 진입 금지
동일 RFL의 ordering·reference-window·codec·vocabulary 수리판 재시험 금지
```

RFL의 관계예측 원리는 양성이었지만, 후보 전체의 필수조건인 GLIM 저장 소유권이 실패했다.
TRUE는 `3,826,891 B`, TOKEN은 `3,638,994 B`였다. TRUE/TOKEN은 `1.051634x`로,
사전등록한 `<=0.90x`와 반대로 TRUE가 `5.16%` 더 컸다. 이 한 항목만으로 최종 실패다.

## 문턱별 판정

| 문턱 | 결과 | 판정 |
|---|---:|---|
| GLIM C/J/T·word-program 왕복 | 오류 0 | 통과 |
| direct 대 2/3/5 Compose | 375,680 edge key, 누락·초과 0 | 통과 |
| TRUE/SHUFFLE/TOKEN/COMMUNITY decode | 751,360 edge, count 오류 0 | 통과 |
| legal mass | 최대오차 `4.44e-16`, outside 0, finite | 통과 |
| 104F/I transfer | exact 대비 `+4.093%p`, control p95 대비 `+3.025%p` | 효과량 통과, tail 표본 `562 < 1,000`으로 확정성 미달 |
| Bayes complete-word read | raw-char 환산 `+0.210332 BPC` | 통과 |
| TRUE 대 SHUFFLE | `0.872567x` | 통과 |
| TRUE 대 TOKEN | `1.051634x` | **실패** |
| TRUE 대 COMMUNITY | `0.913041x`, order build도 더 빠름 | 통과 |
| warm complete-row read | p95 `10.2 us` | 통과 |
| disk·elapsed | `5,434,363 B`, `66.71 s` | 통과 |
| peak working set | Windows API가 값을 반환하지 않음 | 미확인 |

기계 결과의 Gate 5는 기존 104 계열의 최소 tail 표본 `1,000`도 함께 요구해 false다. 실제 등록 효과량
두 개는 모두 통과했으므로 이는 음성 효과가 아니라 표본 부족이다. Gate 9도 p95·disk·elapsed 실패가
아니라 peak working-set 계측 불가 때문에 false다. 어느 쪽도 Gate 7의 확정 실패를 바꾸지 않는다.

## 먹힌 이유와 실패 이유

먹힌 부분은 명확하다. 말뭉치가 만든 완전한 단어 관계 count와 최대 4개 contextual pointer는
비벡터 상태에서도 next-word 조건부 분포를 개선했다. 또한 canonical GLIM 순서는 SHUFFLE보다
lexicon을 `466,049 B 대 1,005,007 B`로 줄였고 전체도 `12.74%` 줄였다. 한글 프로그램의 구조적
접두 공유는 실제 바이트 이득을 냈다.

실패 원인도 명확하다. GLIM 순서는 **lexicon locality**에는 강했지만 **relation payload locality**에는
부족했다. TOKEN의 row payload는 `2,624,500 B`, TRUE는 `2,858,823 B`였다. TOKEN의 빈도순 정렬이
관계 target gap을 더 줄여 GLIM lexicon 이득을 상쇄했다. 따라서 현재 RFL은 좋은 비벡터 관계예측기일
수는 있어도, GLIM 고유 알고리즘이 TOKEN보다 작은 총장부를 만든다는 주장은 틀렸다.

## 증거 고정

- 코드 SHA-256: `20F73CB62AFEB4DF5BCE5B1303571A51DF504C30E296BFC1BCBB7A36EB7D809D`
- 결과 SHA-256: `050EB12BB0A10EA66BEB4652FCFC3F87382FE1BE8CE309A6C149FEBE363B092B`
- 결과: `GLIM4_P_RFL_1M_ORACLE_RESULT_20260831.json`

