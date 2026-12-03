# GLIM4-A/DCL TRUE 1M 사전등록

날짜: 2026-08-31  
상태: `LOCKED__AWAITING_EXPLICIT_EXECUTION_APPROVAL`

## 판정

`READY_FOR_APPROVAL__NON_REPEAT_ENGINEERING_HYPOTHESIS`

이 실험은 GLIM4-A의 drop-free 분산 Write와 exact Compose를 검증한다. BPC·속도·전력·Transformer
승리 실험이 아니며 GPU를 사용하지 않는다.

## 사용자 지시 잠금

```text
목표:
  GLIM bit 구조장부를 포함한 총시스템으로 Transformer T64 대비 품질·용량·속도·전력을 개선한다.

반드시 지킬 것:
  canonical GLIM 실행, exact count, singleton 보존, 합법 joint output, 총비용 회계.

하면 안 되는 것:
  DSRW/BSEW rail·shard·sort·threshold 수리, raw event 외장, 외부 embedding/model/teacher,
  파라미터만의 승리 주장, 결과 뒤 gate 변경.

이번에 허가된 범위:
  종이 설계와 사전등록. 아래 코드 작성·CPU 실행은 별도 명시 승인 전 금지.
```

## GOAL 카드

```text
활성 GOAL 원문:
  GLIM4-A 총시스템 효율 GOAL.

현재 미해결 병목:
  frozen 저장·Read는 100M까지 통과했지만 raw corpus에서 drop-free exact 장부를 만드는
  memory-scalable Write와 실제 Compose는 1M 이후 미완성이다.

후보가 병목을 바꾸는 직접 메커니즘:
  raw 사건 전체를 외장하지 않고 chunk 안에서 먼저 exact aggregate한 summary와 64-bit
  boundary capsule만 associative하게 합성한다.

직접 측정값:
  monolithic DSW와 11개 배열 byte-exact, bracket hash 일치, event conservation, drop 0,
  raw-event external bytes 0, peak RSS·temp·write bytes·elapsed.

성공 시 달라지는 것:
  1M drop-free 분산 Writer/Compose가 성립하고, 1M end-to-end Pareto screen을 열 수 있다.

범위 이탈이 아닌 근거:
  새 GOAL의 첫 미완 부품을 직접 닫는다. 예측법칙이나 의미기관으로 확대하지 않는다.
```

## 성공원인에서 나온 가설

```text
관측된 성공:
  DSW는 1M 모든 사건을 drop 0으로 보존했고 SDTL은 overlap topology를 100M까지 exact 압축했다.

지지된 원인:
  미래예측 증거를 버리지 않는 exact count와, 독립 key가 아닌 겹치는 bitstream 구조.

아직 없는 능력:
  전체 raw event 배열 없이 여러 학습 조각을 exact하게 합성하는 scalable Write.

새 메커니즘:
  singleton 포함 chunk count summary + fixed boundary capsule + streaming count union.

고유 예측:
  분할·괄호 방식과 무관하게 monolithic DSW의 최종 배열과 정확히 같다.

반증:
  배열 1 byte 차이, 경계사건 누락/중복, singleton 조기삭제, raw-event 외장, RSS/IO/time gate 실패.
```

## DCL 상태와 연산

order `k` 장부를 다음으로 정의한다.

```text
C_k(X) = multiset{ (X[i-k:i], X[i]) | k <= i < |X| }
```

`State(X)`는 다음을 보존한다.

- bit length
- first/last `min(64, |X|)` bits와 유효길이
- order64의 모든 unique `(key,n0,n1)`, total=1 포함
- dense order20 `(n0,n1)`
- global zero/one count
- canonical code/length table identity

### Write

각 250,000-character chunk의 GLIM bitstream을 RAM 안에서 DSW sort/run-aggregate한다. disk에는 raw event나
target rail이 아니라 singleton을 포함한 sorted unique count summary만 기록한다.

### Compose

비트열 `A`, `B`와 order `k`에서 B의 경계 target 위치는 다음이다.

```text
j0 = max(0, k - |A|)
j1 = min(k, |B|)            # exclusive
j in [j0, j1)

history = suffix_(k-j)(A) || prefix_j(B)
target  = B[j]
```

경계사건 수는

```text
r_k(A,B) = max(0, min(k,|B|) - max(0,k-|A|))
```

이며 order64는 최대 64개, order20은 최대 20개다. 기존 문서의 `최대 63개` 표기는 폐기한다.

```text
C_k(A || B) = C_k(A) + C_k(B) + Cross_k(A,B)
```

sorted row는 streaming union하며 count를 더한다. total=1 삭제와 uint16/overflow pack은 전체 Compose가 끝난
뒤 한 번만 한다. head/tail capsule도 문자열 결합과 같은 방식으로 갱신하므로 Compose는 associative여야 한다.

### Read / Credit / LegalOutput

- Read: mutable summary exact count; freeze 뒤 기존 SDTL+RPPER address/posterior Read
- Credit: 기존 KT next-bit likelihood
- LegalOutput: canonical prefix-free GLIM trie의 합법 문자확률 exact normalization

## 과거 실패와 비동형 감사

| 계열 | 실패/상태 | DCL의 차이 |
|---|---|---|
| DSW | 1M exact PASS, 전체 사건 RAM sort | 성공 kernel만 chunk-local로 사용 |
| DSRW | zero/one rail 전체를 RAM에 보존, RSS FAIL | rail 없음, chunk summary만 외장 |
| BSEW | raw 사건 `Theta(E)`를 512 mmap shard에 외장, RSS FAIL | raw-event 외장 0, aggregate `Theta(sum U_chunk)`만 합성 |

summary가 raw `(key,target)` run으로 바뀌거나 global external sort를 수행하면 즉시 `BLOCKED_REPEAT`다.

## 고정 입력

- Python: `D:\글림파일들\.python312\python.exe`
- cache: `GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz`
- cache SHA-256: `ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015`
- TRUE train chars: `1,000,000`
- seed: `714101`
- base chunks: `250000,250000,250000,250000`
- reference code SHA-256: `ff121f91249f942b1f9b3fb15ac7ae09220afc2dbea43295709e47ff3930b4df`
- reference result SHA-256: `a7a5eb542c7b029ec2b38babac15534544090843dda5e490b7ac5698d0872aa7`
- reference manifest SHA-256: `db7dcb34dcffd01379949d624842de0ef9e02b6f3b28f9b9cf7220ca1c991e7b`

## 코드 전·자연 1M 반례

### boundary microaudit

- order 20/64
- segment length `0..65`
- all-zero, all-one, alternating, fixed-seed random patterns
- direct concatenation 대 Compose의 event multiset exact 비교

### natural 1M

4개 base summary를 한 번 만든 뒤 다음을 비교한다.

- 2-way equal: `(A+B) + (C+D)`
- 2-way unequal: `A + (B+C+D)`
- 4-way: 순서보존 Catalan 5개 괄호 묶음 전부

비최종 bracket 결과는 canonical record stream을 SHA-256 sink로 흘려 hash만 남긴다. 한 결과만 final artifact로
원자 확정하고, child/intermediate는 hash와 conservation 기록 뒤 제거한다.

## 고정 성공 gate

### exact

1. 다음 11개 배열의 dtype/shape/raw bytes/file SHA가 DSW reference와 모두 동일.
   `keys`, `zero16`, `one16`, `overflow_positions`, `overflow_zero`, `overflow_one`,
   `short_zero`, `short_one`, `stats`, `codes`, `lengths`
2. Catalan 5개와 2-way regroup hash가 모두 동일.
3. `train_bits=20,535,265`.
4. order64 count sum `20,535,201`, order20 count sum `20,535,245`.
5. unique before prune `5,458,669`, singleton `3,184,324`, live `2,274,345`, overflow `0`.
6. deployed bytes `35,698,557`, raw array bytes `35,697,149`.
7. dropped event `0`, early singleton prune `0`, raw external event bytes `0`.

manifest 전체 SHA는 DCL provenance가 다르므로 reference와 같게 요구하지 않는다. 대신 array hashes와 위 수치를
고정하고 DCL manifest에 ordered chunk range/hash와 Compose tree를 기록한다.

### resource

- observed peak RSS `<536,870,912 B` (512 MiB)
- simultaneous peak temp disk `<=268,435,456 B` (256 MiB)
- cumulative process write bytes `<=536,870,912 B` (512 MiB)
- boundary audit부터 exact compare까지 elapsed `<=60s`
- GPU 사용 `0`

## 즉시 중단

한 gate라도 실패하면 다음을 전부 금지한다.

- 10M 실행
- chunk size, merge fan-in, sort, gate 변경
- DSRW/BSEW 수리 또는 같은 알고리즘 재실행

## 실행할 정확한 명령

코드 작성 승인 뒤 다음 한 파일만 만들고 compile/load 검사를 통과한 다음, 별도 실행 승인 범위에서 이 명령 한
번만 실행한다.

```powershell
& 'D:\글림파일들\.python312\python.exe' -X utf8 `
  'D:\글림파일들\GLIM4_A_DCL_TRUE_1M.py' `
  --cache 'D:\글림파일들\GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz' `
  --train-chars 1000000 `
  --chunk-layout 250000,250000,250000,250000 `
  --reference-source 'D:\글림파일들\GLIM4_A_DSW_TRUE_1M_20260830' `
  --reference-result 'D:\글림파일들\GLIM4_A_DSW_TRUE_1M_RESULT_20260830.json' `
  --boundary-orders 20,64 `
  --boundary-max-len 65 `
  --seed 714101 `
  --peak-bytes-gate 536870912 `
  --temp-bytes-gate 268435456 `
  --write-bytes-gate 536870912 `
  --elapsed-gate 60 `
  --output 'D:\글림파일들\GLIM4_A_DCL_TRUE_1M_20260831' `
  --result 'D:\글림파일들\GLIM4_A_DCL_TRUE_1M_RESULT_20260831.json'
```

## 예정 산출물

- `GLIM4_A_DCL_TRUE_1M.py`
- `GLIM4_A_DCL_TRUE_1M_RESULT_20260831.json`
- `GLIM4_A_DCL_TRUE_1M_VERDICT_2026-08-31.md`
- gate 통과 시 `GLIM4_A_DCL_TRUE_1M_20260831/`

## 다음 단계 경계

DCL exact/RSS PASS만으로 10M을 열지 않는다. 기존 1M frozen GLIM4-A를 대상으로 장부·compiler·필수 runtime
buffer를 포함한 총용량, full legal-character BPC, end-to-end chars/s, joule/character의 1M Pareto screen을
별도 사전등록한다. 그 screen까지 생존해야 10M DCL을 제안할 수 있다.

