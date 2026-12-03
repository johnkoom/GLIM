# GLIM4-P 연속탐색 Cycle 144 — HBR-KT pure-Python algebra toy 사전등록

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-KT`  
판정: `WITHDRAWN_BY_CYCLE148__NO_CODE_OR_RUN`

```text
ALGORITHM_AUTHORITY = CYCLE143
POSTERIOR_CORRECTION_AUTHORITY = CYCLE145
PARTITION_PRIOR_AUTHORITY = CYCLE146
MATCHED_CONTROL_AND_PROVENANCE_AUTHORITY = CYCLE147
GOAL_ALIGNMENT_CLOSURE_AUTHORITY = CYCLE148
CODE = NOT_WRITTEN
RUN = NOT_RUN
NATURAL_FILES = FORBIDDEN
DOCKER = FORBIDDEN
GPU = FORBIDDEN
EXTERNAL_DEPENDENCY = FORBIDDEN
```

## 단일 목적

HBR-KT의 KT evidence, CRP partition prior, posterior unseen-edge Read, sparse trie 합, bounded Compose와
legal mass가 한 개의 self-contained discrete probability law인지 CPU toy로 반증한다. 자연 성능,
scalable fitter, compression, Transformer 비교는 검사하지 않는다.

## 고정 toy

```text
seed = 4_144_001
WORD = 6
SEGMENT = 4
LITERAL = 4
relations = CONTEXT(S-W), FORM(W-L)
arms = TRUE, SHUFFLE, TOKEN
partition search = 모든 unlabeled set partition exhaustive enumeration
```

세 arm은 CONTEXT가 exact 같고 FORM의 모든 WORD row degree가 `4`, 모든 LITERAL column degree가 `6`이다.
TRUE/SHUFFLE/TOKEN의 고정 count matrix는 Cycle147 원문을 사용한다. 즉 total뿐 아니라 row/column margin이
exact 같고 TOKEN rows는 unique다. synthetic 결과를 natural ownership으로 세지 않는다.

## exact gate

1. 1~8 alphabet, 100 fixed count sequence에서 sequential add-half product와 `KT_K(c)` gamma form의
   log error `<=1e-12`.
   추가로 두 relation의 hierarchical sequential product와 `M_R` gamma 합의 log error도 `<=1e-12`.
2. `N=1..6`의 모든 unlabeled set partition에서 `CRP(alpha=1)` probability sum error `<=1e-12`이고,
   100 canonical partition relabel permutation에서 `J` absolute error `<=1e-12`.
3. `6 x 4 x 4` 모든 set partition exhaustive MAP을 두 번 계산해 canonical partitions와 `J`가 exact 동일.
4. three-arm CONTEXT identity와 FORM의 모든 row degree, column degree, multiplicity/capacity 계약 exact.
5. empty/nonempty prefix 100개에서 `omega`, `p(b|a,h)`, corrected `p(w|b,h)`, `q(w|h)` 각각
   mass error `<=1e-12`; `w1`/`w2` 반복 반례가 `3/4` 대 `1/4` exact.
6. 모든 toy executable trie node에서 corrected `T+A` 식의 `M(v|h)`와 brute `sum q(w|h)`
   error `<=1e-12`.
7. WORD-ID/OOV tail을 쓰는 10,000 fixed random **whitespace-aligned closed word-event** chunk triple에서
   `S(A++B)=Compose(A,B)`와 결합법칙 exact.
8. 1,000 legal branch에서 base/HBR mixture mass error `<=1e-12`.
9. target-before-Write 1,000 cases exact, natural files opened `0`.
10. FORM 제거/TRUE/SHUFFLE/TOKEN 중 적어도 두 arm에서 MAP partition 또는 held-out Read가 달라져
    FORM→shared partition→Read 경로가 실제 작동.

모두 통과하면
`PASS_HBR_KT_ALGEBRA_TOY__SCALABLE_FITTER_AND_NATURAL_1M_STILL_UNVALIDATED`다.

하나라도 수학 gate가 깨지면 `SEALED_FAIL_HBR_KT_ALGEBRA`; hard wall/RSS만 넘으면
`BLOCKED_HBR_KT_TOY_ENGINEERING`. 결과 뒤 식, seed, toy graph, control을 고쳐 재실행하지 않는다.

## 자원

```text
CPU only
hard wall = 120 seconds
peak working set <= 1 GiB
expected = 10~60 seconds
GPU = 0
Docker = 0
natural data = 0
```

## 생성 artifact

```text
D:\글림파일들\GLIM4_P_HBR_KT_PURE_PYTHON_TOY.py
D:\글림파일들\.hbr_kt_pure_python_toy\glim4_p_hbr_kt_pure_python_toy_results.json
D:\글림파일들\GLIM4_P_HBR_KT_PURE_PYTHON_TOY_VERDICT_2026-08-30.md
```

하나라도 이미 존재하면 `BLOCKED_ARTIFACT_EXISTS`다. code와 verdict는 `apply_patch`, result는 script의
exclusive atomic create만 허용한다.

## 정확한 실행 preview

```powershell
py -X utf8 D:\글림파일들\GLIM4_P_HBR_KT_PURE_PYTHON_TOY.py `
  --output D:\글림파일들\.hbr_kt_pure_python_toy\glim4_p_hbr_kt_pure_python_toy_results.json `
  --seed 4144001
```

120초 host hard wall을 별도로 걸고 process exit, wall time, peak working set, Python version, code SHA-256,
gate별 exact 수치를 result/verdict에 기록한다.

## 승인 관문

Cycle148이 READY를 철회했다. 아래 과거 문구는 더 이상 code/run을 승인하지 않는다.

```text
HBR-KT 순수 Python 대수 toy 코드 작성과 CPU 1회 실행 승인
```

HBR-KT는 새 증거로 구조 폐쇄를 뒤집기 전까지 code, CPU toy, natural 1M, Docker, GPU를 실행하지 않는다.
