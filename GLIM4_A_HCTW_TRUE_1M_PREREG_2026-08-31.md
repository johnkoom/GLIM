# GLIM4-A/HCTW TRUE 1M 사전등록

날짜: 2026-08-31  
상태: `LOCKED__AWAITING_EXPLICIT_CODE_APPROVAL`

```text
판정: READY_FOR_CODE_APPROVAL__RUN_NOT_AUTHORIZED
CODE = NOT_WRITTEN
CPU_DATA_RUN = NOT_RUN
GPU = 0
```

## 범위

HCTW는 canonical 한글 글자의 C/J/T 실행 프로그램과 글자경계를 이용해 DCL V2의
all-bit event live-state를 character-depth stripe로 전치하는 exact Writer다.

```text
목표:
  drop-free order20/64 Write와 DCL Compose를 TRUE 1M에서 exact 검증하고,
  448 MiB Job gate와 60초 gate를 그대로 통과한다.

주장하지 않는 것:
  새 의미·장거리 predictor, BPC 개선, T64 승리, 10M 허가,
  sort/merge 자체의 GLIM 독점성.
```

권위 가설 감사:

- `GLIM4_A_HCTW_HYPOTHESIS_AUDIT_2026-08-31.md`
- SHA-256: `e20492e40401c9634f902f4a825969e8c4515d8b776455ffb5f4b4008f135764`

## 고정 입력

- Python: `D:\글림파일들\.python312\python.exe`
- cache: `GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz`
- cache SHA-256: `ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015`
- TRUE train chars: `1,000,000`
- train raw-array SHA-256: `20c79a357a67b61f515ef4fd2801b42aad7dde38d02d2e18f117b8388a6f1c98`
- codes raw-array SHA-256: `10128558b155e47597706525e78dcf032a20bc97920c366c8c4f627ab9843417`
- lengths raw-array SHA-256: `fe366eafbe644a08ffd1adf685aef64b4c2f168ef737a493a9770f217f3dda4a`
- code length min/max: `5 / 49`
- DCL V2 sealed source SHA-256:
  `2372454c04db2b539a197eaef06b4f5890958085591611cf8fbb46d442fe90f1`
- DSW reference result: `GLIM4_A_DSW_TRUE_1M_RESULT_20260830.json`
- DSW reference artifact: `GLIM4_A_DSW_TRUE_1M_20260830`

cache extraction과 source/reference identity 검사는 DCL V2 계약을 변경하지 않는다. 봉인된 DCL
파일은 수정·실행하지 않는다. 고정 hash가 일치할 때 pure extraction, descriptor, microaudit,
boundary-Compose 검증 규칙만 재사용한다.

## 논리 구간

```text
A = [0, 250000)
B = [250000, 500000)
C = [500000, 750000)
D = [750000, 1000000)
```

bit-event cap에 따른 physical split은 사용하지 않는다. 각 논리 구간에서 글자 수가 HCTW stripe의
고정 상한이다. separator, reset, padding bit는 넣지 않는다.

## canonical 한글 프로그램 계약

각 cache character에 대해 C/J/T 또는 special legal program을 compiler로 다시 실행한다.

1. 생성한 `(code:uint64,length:uint8)`가 고정 cache table과 전 행 byte-exact여야 한다.
2. Hangul은 Unicode 완성글자 identity에서 C/J/T를 가역 분해한 뒤 canonical primitive 순서로 실행한다.
3. special은 고정 legal program만 허용한다.
4. full code table을 임의 bit label처럼 신뢰해 prefix를 생성하는 우회경로는 금지한다.
5. encode/decode, prefix-free, target outside, illegal path 수가 기존 GLIM-C 계약과 같아야 한다.

## HCTW Write

논리 구간마다 첫 pass에서 다음 배열과 sufficient state만 만든다.

```text
ids:int32[N]                 # read-only staging slice
bit_offsets:uint64[N]        # segment 시작부터 글자 직전까지의 bit 수
boundary64:uint64[N]         # 글자 시작 직전 최근 64 bit, low aligned
short_zero/one:uint32[2^20]
global_zero/one:uint64
head64/tail64 value+length
```

둘째 pass는 `j=0..48`을 순서대로 돈다. `length_i>j`이며
`bit_offsets_i+j>=64`인 글자만 포함한다.

```text
prefix_(i,j) = first j bits produced by executing character i's canonical program
key_(i,j)    = ((boundary64_i << j) | prefix_(i,j)) mod 2^64
target_(i,j) = canonical program bit j
```

target 0/1을 별도 uint64 배열에 넣고 각 rail을 in-place sort한다. 파일 namespace에
`logical_segment, j, target`을 넣으므로 payload에는 uint64 key만 쓴다. 같은 stripe 안의 duplicate를
미리 제거하거나 count로 바꿔도 되지만 worst-case write projection은 raw key 8 byte/event로 계산한다.

한 stripe가 끝나기 전에 다른 stripe key 배열을 만들지 않는다. all-bit key/target array, argsort index,
Patricia node, hash/probe table은 금지한다.

## lazy leaf와 Compose

한 논리 구간의 long-count leaf는 최대 98개 sorted rail file을 k-way merge해 `(key,zero,one)`을
오름차순으로 내는 재실행 가능한 iterator다. 중간 segment count 파일은 쓰지 않는다.

Compose는 DCL 식만 쓴다.

```text
j0 = max(0, k-|A|)
j1 = min(k, |B|)
j in [j0,j1)
history = suffix_(k-j)(A) || prefix_j(B)
target  = B[j]

C_k(A++B) = C_k(A) + C_k(B) + Cross_k(A,B)
```

각 iterator 재실행 전 rail file size/SHA를 확인한다. singleton은 모든 Compose가 끝난 final stream에서만
삭제하고 uint16/overflow packing도 그 뒤에만 한다.

## State/Write/Compose/Read/Credit/LegalOutput

```text
State:
  canonical character-program compiler, boundary64/bit offsets,
  sorted depth-target rails, short/global counts, head/tail and provenance.

Write:
  character-major boundary pass + depth-major exact key emission.

Compose:
  sorted count union + exact Cross; Catalan grouping과 무관한 동일 count state.

Read:
  DSW 11-array를 byte-exact 생성한 뒤 기존 SDTL/RPPER adapter만 사용.

Credit:
  exactness, event conservation, peak RAM, disk/write bytes, elapsed.

LegalOutput:
  기존 canonical GLIM terminal projection과 normalization을 변경하지 않음.
```

## microaudit

### scalar event identity

- code lengths `5, 19, 20, 21, 48, 49`
- leading-zero code, all-zero, all-one, alternating, deterministic random
- boundary event exactly at absolute bit `20` and `64`
- key `0`, `2^64-1`, shift/drop high-bit cases
- occurrence-major direct Write 대 HCTW stripe merge의 order20/64 full count exact

### DCL Compose identity

- order 20/64
- DCL RNG/seed `714164`
- 2-segment `0..65` 전 길이쌍과 five families
- 3-segment 고정 길이집합, five families, random triple 4,096개
- direct, `(A+B)+C`, `A+(B+C)` full state exact

## natural TRUE 1M gate

1. cache/train/codes/lengths와 가설 감사 SHA가 고정값과 일치.
2. canonical program 재실행 결과가 codes/lengths 전 행 byte-exact.
3. 네 논리 구간이 `[0,1M)`을 무중복·무공백으로 덮음.
4. 각 stripe event 수 합이 segment의 `max(0,bits-64)`와 일치.
5. 전체 `train_bits=20,535,265`, order64 events `20,535,201`, order20 events `20,535,245`.
6. Catalan 5개 full-state canonical SHA와 conservation이 동일.
7. DSW reference의 11개 배열 dtype/shape/raw bytes/file SHA가 모두 동일.
8. unique before prune `5,458,669`, singleton `3,184,324`, live `2,274,345`, overflow `0`.
9. deployed bytes `35,698,557`, raw array bytes `35,697,149`.
10. dropped event, collision, probe cap, Patricia node, all-bit raw event array가 모두 `0`.
11. final serialize 전후 full summary SHA와 count conservation이 동일.
12. GPU 사용 `0`, 외부 model/weight/embedding/teacher `0`.

## resource gate

heavy runner와 descendant는 하나의 Windows Job Object 안에 둔다.

```text
Job hard limit                       469,762,048 B
supervisor peak                     <67,108,864 B
supervisor + Job peak               <536,870,912 B
simultaneous temp disk              <=469,762,048 B
cumulative process-tree writes      <=536,870,912 B
cache verify through exact compare  <=60 s
```

정적 payload 상한:

```text
sorted raw long rails  = 20,535,201 * 8 = 164,281,608 B
four short summaries  = 4 * 8,388,608  =  33,554,432 B
train staging                                  4,000,128 B
reference-sized final                         35,698,557 B
```

headers, manifests, result, merge buffers와 runtime allocation을 별도 기록한다. lazy Catalan/final passes는
rail을 읽기만 하며 중간 long-count 파일을 쓰지 않는다.

## matched 구조 소유권 경계

이번 TRUE 판은 exact Writer 성립만 검사한다. GLIM 고유 build 이득을 주장하려면 후속 별도 사전등록에서
TRUE/SHUFFLE/TOKEN에 동일 character count, codeword-length budget, stripe/rail/merge 구현과 resource gate를
주고 아래를 모두 보고해야 한다.

```text
peak bytes / emitted events
elapsed / emitted events
temp bytes / emitted events
canonical compiler execution cost
```

TRUE가 controls보다 낫지 않으면 HCTW는 generic transposed-code compiler 부품으로만 남는다. 이번 PASS를
GLIM 고유 predictor 소유권으로 합산하지 않는다.

## 실패·폐쇄

exact, resource, elapsed 항목 하나라도 실패하면 `HCTW_TRUE_1M_CLOSED`다. 같은 코드 재실행,
logical segment 크기, depth grouping, sort kind, Job/temp/write/time gate, run encoding을 사후 변경한
수리판은 금지한다. 실패원인에서 다른 live-state 불변량이 먼저 도출될 때만 새 이름으로 감사한다.

## 코드 승인 범위

별도 명시 승인 뒤 새 파일 `GLIM4_A_HCTW_TRUE_1M.py` 하나만 작성한다. 그 승인으로 허용되는 검증은
source hash, `py_compile`, `--help`, import-side-effect 검사와 data-free scalar microaudit까지다.
cache를 여는 natural smoke/실행은 별도 승인 전 금지한다.

예정 산출물:

```text
GLIM4_A_HCTW_TRUE_1M.py
GLIM4_A_HCTW_TRUE_1M_20260831/
GLIM4_A_HCTW_TRUE_1M_RESULT_20260831.json
GLIM4_A_HCTW_TRUE_1M_VERDICT_2026-08-31.md
```

## 다음 단계

HCTW PASS는 A의 exact Writer 공학만 통과한다. BPC, 장문맥, 대칭 total bytes, T64 checkpoint,
same-device chars/s와 joule/character를 모두 별도 측정하기 전에는 10M이나 Transformer 승리를 열지 않는다.
