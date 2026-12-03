# GLIM4-A/DCL TRUE 1M V2 사전등록

날짜: 2026-08-31  
상태: `LOCKED__AWAITING_EXPLICIT_CODE_APPROVAL`

## 판정

`READY_FOR_CODE_APPROVAL__V1_STATIC_CAUSE_REMOVED`

V1의 DCL 수학은 유지하고, 100M NPZ base retention, char-count chunk, in-process merge라는 정적
실패원인만 제거한다. 이 문서는 코드 작성 권한이나 실행 권한이 아니다.

## 사용자 GOAL 잠금

```text
GLIM bit 구조장부를 포함한 총시스템으로 Transformer T64 대비
품질, 총 배포용량, end-to-end 속도, joule/character를 개선한다.

DCL V2의 범위:
  drop-free exact Write와 associative Compose의 1M 공학 검증.

DCL V2가 주장하지 않는 것:
  BPC 향상, inference 가속, T64 승리, 10M 진입 허가.
```

## V1 폐기 근거

권위 감사: `GLIM4_A_DCL_1M_STATIC_IMPLEMENTATION_AUDIT_2026-08-31.md`

- V1 live-allocation 하한: `541,866,186 B = 516.76 MiB`
- V1 gate: `<536,870,912 B = 512 MiB`
- 따라서 V1 명령은 실행하지 않는다.

## 고정 입력과 권위 hash

- Python: `D:\글림파일들\.python312\python.exe`
- cache: `GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz`
- cache file SHA-256: `ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015`
- TRUE train chars: `1,000,000`
- train raw-array SHA-256: `20c79a357a67b61f515ef4fd2801b42aad7dde38d02d2e18f117b8388a6f1c98`
- codes raw-array SHA-256: `10128558b155e47597706525e78dcf032a20bc97920c366c8c4f627ab9843417`
- lengths raw-array SHA-256: `fe366eafbe644a08ffd1adf685aef64b4c2f168ef737a493a9770f217f3dda4a`
- code length min/max: `5 / 49`
- seed provenance: `714101` (TRUE table 값에는 영향 없음)
- reference code SHA-256: `ff121f91249f942b1f9b3fb15ac7ae09220afc2dbea43295709e47ff3930b4df`
- reference result SHA-256: `a7a5eb542c7b029ec2b38babac15534544090843dda5e490b7ac5698d0872aa7`
- reference manifest SHA-256: `db7dcb34dcffd01379949d624842de0ef9e02b6f3b28f9b9cf7220ca1c991e7b`

`train/codes/lengths` hash는 C-contiguous raw array bytes 기준이다.

## 입력 계약

1. cache file SHA를 먼저 확인한다.
2. `fixed_inputs()`를 호출하지 않는다.
3. ZIP의 `train.npy` header가 `int32[100,000,000]`, C-order인지 확인한다.
4. compressed member를 input/output 각각 최대 1 MiB buffer로 순차 decode하여 앞 1M id만
   `train1m.npy`에 기록하고 즉시 중단한다. 무제한 `read()`와 whole-member `frombuffer`를
   금지하며 100M train과 validation은 RAM에 올리지 않는다.
5. staging array의 raw SHA가 위 train hash와 정확히 같아야 한다.
6. `chars.npy`만 독립적으로 읽고 canonical TRUE code table을 한 번 생성한다.
7. worker는 read-only `train1m.npy`, `codes.npy`, `lengths.npy` slice만 받는다.

## 분할 계약

canonical 1M character stream을 먼저 다음 네 논리 구간으로 고정한다.

```text
A = [0, 250000)
B = [250000, 500000)
C = [500000, 750000)
D = [750000, 1000000)
```

각 논리 구간 안에서만 greedy physical split을 수행한다.

```text
EVENT_CAP = 3,000,000
physical chunk total_bits <= EVENT_CAP + 64
다음 문자 codeword를 더하면 위 한계를 넘을 때 문자 경계에서 cut
padding / separator / reset bit = 0
```

각 physical worker의 order64 내부 event 수는 최대 3,000,000이다. code length `5..49`와 전체
bit 수로부터 physical chunk 수의 정적 상한은 10이다. 실제 경계는 결과가 아니라 입력과 위 greedy
규칙만으로 결정하며 manifest에 기록한다.

## 상태와 연산

physical `State(X)`:

```text
char_start/end, bit_length
head64 value/length, tail64 value/length
long sorted unique (key:uint64, zero:uint32, one:uint32), singleton 포함
short_zero:uint32[2^20], short_one:uint32[2^20]
global_zero:uint64, global_one:uint64
cache/train/codes/lengths identity
```

head/tail bitstring은 low-aligned unsigned integer로 저장한다. leading zero는 value가 아니라 length로
보존하며 결합은 `concat(a,la,b,lb) = ((a << lb) | b, la+lb)`다. 64 bit를 넘으면 head는 왼쪽
첫 64 bit, tail은 오른쪽 마지막 64 bit만 취한다.

`Write`는 기존 DSW와 같은 MSB-first canonical bit 방출과 exact sort/run aggregate를 사용한다.
raw `(key,target)` 배열은 worker RAM 안에서만 존재하며 disk에는 절대 쓰지 않는다.

`Compose(A,B)`의 boundary target은 order `k`에서 다음으로 고정한다.

```text
j0 = max(0, k - |A|)
j1 = min(k, |B|)             # exclusive
j in [j0, j1)
history = suffix_(k-j)(A) || prefix_j(B)
target = B[j]

C_k(A || B) = C_k(A) + C_k(B) + Cross_k(A,B)
```

order64 boundary는 최대 64개, order20은 최대 20개다. long rows는 leaf stream당 256 KiB,
최대 leaf 10개, sink 1 MiB 이내 buffer로 lazy sorted union한다. order20 composite scratch는
32 MiB 이내다. `concatenate`, global `argsort`, output-size `np.empty(U)`, memmap 전체 page
walk와 whole-file `frombuffer`를 금지한다.

singleton 삭제와 uint16/overflow packing은 최종 Compose stream에서만 수행한다.

## 정적 자원 상한

heavy runner와 모든 자식은 448 MiB commit limit의 Windows Job Object 하나에 넣는다. stdlib-only
supervisor의 `PeakWorkingSetSize`는 64 MiB 미만이어야 한다. 보수 판정은
`supervisor peak + PeakJobMemoryUsed < 512 MiB`이며, job memory limit hit는 즉시 실패다.

cache extraction, physical Write, Compose/finalize는 서로 겹치지 않는다. extraction은 ZIP과
decoder를 닫고 buffer를 해제한 뒤에만 worker를 연다. physical worker는 엄격히 한 번에 하나씩
직렬 실행하며 cache ZIP을 열지 않는다. parent/runner는 worker 실행 중 count array나 train slice를
보존하지 않는다.

```text
기존 DSW run-stage 보수 배열 bound: 58 * E
E <= 3,000,000
58E + dense short rails <= 182,388,608 B
```

여기에 최대 250K ids, Python/Numba/sort scratch가 더해지므로 실제 hard gate는 별도로
`PeakWorkingSetSize < 512 MiB`를 적용한다.

physical chunk 수 `N <= 10`일 때 base temp의 보수 상한은 다음과 같다.

```text
long summary <= 16 * 20,535,265       = 328,564,240 B
short summaries <= 8,388,608 * 10    =  83,886,080 B
train1m.npy                           =   4,000,128 B
subtotal                              = 416,450,448 B
```

따라서 header/meta 여유를 포함한 simultaneous temp gate를 실행 전에 `448 MiB`로 고정한다.
비최종 Compose는 record를 쓰지 않고 canonical SHA/conservation sink로만 흘린다.

base temp와 reference-sized final artifact의 cumulative write 보수치는 약 452.2 MB이므로
process-tree cumulative write gate는 `512 MiB`로 고정한다.

final stream은 두 번 읽는다. 1차 pass는 unique/singleton/live/overflow와 각 `.npy` projected bytes만
계산한다. reference cardinality와 temp/write projection이 모두 통과할 때만 고정 shape header를 쓰고,
2차 pass에서 final arrays를 순차 기록한다. 1차가 다르면 output file을 만들지 않는다.

## 고정 검증

### microaudit

- order 20/64
- RNG: NumPy `PCG64`, seed `714164`
- 2-segment: `(lenA,lenB)`의 `0..65` 전 조합. ZERO, ONE, ALT0, ALT1과 각 길이쌍당
  RNG bit pair 1개를 lexicographic 길이 순서로 생성
- 3-segment: 길이 집합 `{0,1,19,20,21,63,64,65}` 전 조합에 위 5개 family를 적용하고,
  추가 random triple `4,096`개는 길이도 `0..65` uniform으로 생성
- direct concatenation 대 Compose의 full state exact
- 3-segment는 direct, `(A+B)+C`, `A+(B+C)`가 모두 exact

### natural 1M

physical summaries를 네 logical stream A/B/C/D의 zero-byte descriptor로 묶은 뒤 다음 다섯
Catalan 괄호를 모두 canonical record SHA와 count conservation으로 비교한다. A/B/C/D와 모든
비최종 Compose는 lazy iterator일 뿐이며 count array나 count file을 절대 materialize하지 않는다.

```text
((A+B)+C)+D
(A+(B+C))+D
(A+B)+(C+D)
A+((B+C)+D)
A+(B+(C+D))
```

한 stream만 final pack하며 DSW reference 11개 배열과 byte-exact 비교한다.

여기서 state SHA는 long row만의 hash가 아니다. canonical UTF-8/sorted-key header 뒤에 다음을
little-endian 순서로 streaming hash한다.

```text
schema/range/bit_length/head_value/head_length/tail_value/tail_length
long sorted rows (key:uint64, zero:uint64, one:uint64)
short_zero:uint64[2^20], short_one:uint64[2^20]
global_zero:uint64, global_one:uint64
cache/train/codes/lengths identity
```

## 고정 성공 gate

### exact

1. `keys`, `zero16`, `one16`, `overflow_positions`, `overflow_zero`, `overflow_one`,
   `short_zero`, `short_one`, `stats`, `codes`, `lengths`의 dtype/shape/raw bytes/file SHA가
   DSW reference와 모두 동일.
2. Catalan 5개 canonical record SHA와 conservation이 동일.
3. `train_bits=20,535,265`.
4. order64 event sum `20,535,201`, order20 event sum `20,535,245`.
5. unique before prune `5,458,669`, singleton `3,184,324`, live `2,274,345`, overflow `0`.
6. deployed bytes `35,698,557`, raw array bytes `35,697,149`.
7. dropped event `0`, early singleton prune `0`, raw external event bytes `0`.
8. physical chunk마다 `events <=3,000,000`; chunk count `<=10`.
9. physical char ranges가 `[0,1,000,000)`을 순서대로 무중복·무공백으로 덮고 logical 경계를
   넘지 않음.
10. 각 chunk ids raw SHA가 staging slice SHA와 같고 모든 chunk의 codes/lengths SHA가 고정
    global SHA와 같음.
11. 각 chunk에서 `sum C64=max(0,bits-64)`, `sum C20=max(0,bits-20)`.
12. serialize 전후 singleton 수와 full summary SHA가 같고 total=1 row가 실제 base file에 보존됨.

### resource

- stdlib-only supervisor 밖의 heavy runner와 모든 descendant를 같은 Job Object에 넣고,
  `supervisor PeakWorkingSetSize + Job PeakJobMemoryUsed <536,870,912 B`
- supervisor peak `<67,108,864 B`, Job Object commit hard limit `469,762,048 B`
- simultaneous temp disk `<=469,762,048 B` (448 MiB)
- cumulative process-tree write bytes `<=536,870,912 B`
- cache verification부터 exact compare까지 elapsed `<=60 s`
- GPU `0`

## 실패와 폐쇄

한 항목이라도 실패하면 `DCL_V2_1M_CLOSED`다. 같은 코드 재실행, event cap/gate/merge 방식 사후 변경,
10M 실행을 금지한다. 실패원인에서 새 비동형 가설이 나오기 전에는 다시 열지 않는다.

## 코드 작성 승인 범위

명시적 승인 뒤 새 파일 `GLIM4_A_DCL_TRUE_1M_V2.py` 하나만 작성한다. 허용 검증은 source hash,
`py_compile`, `--help`, import-side-effect 검사까지다. cache를 읽는 smoke와 CPU data run은 포함하지
않는다.

## 별도 실행 승인 뒤 사용할 명령

```powershell
& 'D:\글림파일들\.python312\python.exe' -X utf8 `
  'D:\글림파일들\GLIM4_A_DCL_TRUE_1M_V2.py' `
  --cache 'D:\글림파일들\GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz' `
  --train-chars 1000000 `
  --logical-splits 250000,500000,750000 `
  --event-cap 3000000 `
  --reference 'D:\글림파일들\GLIM4_A_DSW_TRUE_1M_20260830' `
  --reference-result 'D:\글림파일들\GLIM4_A_DSW_TRUE_1M_RESULT_20260830.json' `
  --boundary-orders 20,64 `
  --boundary-max-len 65 `
  --seed 714101 `
  --peak-bytes-gate 536870912 `
  --temp-bytes-gate 469762048 `
  --write-bytes-gate 536870912 `
  --elapsed-gate 60 `
  --output 'D:\글림파일들\GLIM4_A_DCL_TRUE_1M_V2_20260831' `
  --result 'D:\글림파일들\GLIM4_A_DCL_TRUE_1M_V2_RESULT_20260831.json'
```

## 다음 단계 경계

DCL V2 PASS만으로 10M을 열지 않는다. 다음 순서는 고정한다.

1. exact DSW계 SDTL artifact와 manifest hash를 고정하고 drop-hash 계열과 혼용 금지
2. FAR와 같은 validation head 200K 및 1,024 position value hash를 고정한 drop-free legal BPC
3. DSW integer count/index exact 및 고정 float tolerance의 SDTL probability adapter 동치 gate
4. 별도 고정 장문맥·합성 반증 gate
5. GLIM/T64 양쪽에 같은 포함규칙으로 artifact, compiler/map/trie, mandatory peak workspace를 더한
   symmetric total bytes
6. 실제 1M T64 checkpoint 확보; 100M checkpoint는 throughput proxy로만 표기
7. 같은 장치, batch1, 같은 raw-input-to-legal-output 범위, thread/cold-load/idle 차감/전력계를
   사전고정한 chars/s와 joule/character
8. GLIM이 T64 대비 BPC·장문맥·total bytes·chars/s·J/char 전 축에서 비악화이고 효율축 하나 이상
   10% 개선일 때만 10M 제안; 미측정 축은 실패
9. 위 각 단계는 별도 사전등록, 코드 승인, 실행 승인을 요구하며 DCL 승인을 재사용하지 않음
