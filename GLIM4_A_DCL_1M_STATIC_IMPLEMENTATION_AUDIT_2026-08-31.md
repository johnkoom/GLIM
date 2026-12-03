# GLIM4-A/DCL 1M 정적 구현 감사

날짜: 2026-08-31  
상태: `V1_COMMAND_WITHDRAWN__NO_CODE_OR_RUN_AUTHORIZED`

## 판정

- DCL의 `chunk-local exact aggregate + boundary Compose` 가설은 살아 있다.
- 기존 `GLIM4_A_DCL_TRUE_1M_PREREG_2026-08-31.md`의 정확한 명령은
  `NOT_READY__STATIC_MEMORY_GATE_FAIL`로 철회한다.
- 실패 원인은 DCL 수학이 아니라 기존 DSW 입력·할당 경로를 `4 x 250K chars`에 그대로 적용한
  구현 계약이다. 해당 명령은 실행하지 않는다.

## 확인된 정적 실패

고정 cache의 실제 NPY 항목은 다음과 같다.

```text
train.npy: int32[100,000,000], data 400,000,000 B, compressed 90,329,635 B
val.npy:   int32[2,000,000],     data   8,000,000 B
chars.npy: object[1,817]
```

`GLIM4_A_ELCC_LOCAL.fixed_inputs()`의
`payload["train"][:train_chars].astype(np.int32, copy=False)`는 압축된 `train.npy` 전체를 풀고,
반환된 1M slice가 100M base 배열을 계속 붙잡는다.

4개 250K chunk의 order64 내부 사건 합은 다음과 같다.

```text
20,535,265 total bits - 4 * 64 = 20,535,009 events
따라서 적어도 한 chunk E >= ceil(20,535,009 / 4) = 5,133,753
```

기존 DSW 정렬 직전에는 `keys(8E) + targets(E) + order(8E) + sorted_keys(8E) +
sorted_targets(E) = 26E` byte가 동시에 살아 있다. order20 두 rail은 8,388,608 B다.

```text
400,000,000 + 8,388,608 + 26 * 5,133,753
= 541,866,186 B
= 516.76 MiB
```

이는 512 MiB gate를 4,995,274 B 넘는 live-allocation 하한이다. Python, code table, 객체,
Numba/JIT, sort scratch와 run-reduction 임시는 포함하지 않았다. OS paging 때문에 순간 RSS가 더 작게
관측될 수는 있지만, 512 MiB 이내라고 정적으로 보장할 수 없으므로 실행 후보가 아니다.

또한 DSW의 `psutil.memory_info().rss` 간헐 샘플은 두 샘플 사이의 transient peak를 놓칠 수 있다.

## V2가 반드시 바꿔야 할 계약

1. `fixed_inputs()`를 사용하지 않는다. ZIP 안 `train.npy` header를 확인한 뒤 앞 1M id만 순차
   decode하며 전체 train/validation을 RAM에 올리지 않는다.
2. TRUE table은 고정 `chars`에서 canonical `true_codewords`를 한 번만 만든다. SHUFFLE/TOKEN을
   나중에 열 경우에만 동일한 전체 1M frequency를 streaming pass로 한 번 계산한다.
3. 250K-character 고정 chunk를 폐기한다. canonical bitstream을 문자 경계에서 자르되,
   `order64 event cap`으로 작업량과 메모리를 제한한다.
4. 각 chunk는 fresh worker에서 singleton 포함 sorted summary를 만들고 종료한다. worker 사이에
   allocator/JIT/cache 입력을 보존하지 않는다.
5. summary row는 1M 범위에서 exact한 `key:uint64, zero:uint32, one:uint32`로 저장한다.
   raw `(key,target)` 사건은 disk에 쓰지 않는다.
6. Compose는 sorted input을 고정 buffer로 순차 merge하고 canonical record를 sink로 흘린다.
   `concatenate`, global `argsort`, 전체 output `np.empty(U)`를 금지한다.
7. singleton 삭제와 uint16/overflow pack은 최종 logical Compose에서만 한다.
8. bracket 검증은 같은 base summary를 읽는 lazy pairwise stream으로 수행하고, 비최종 결과는
   SHA-256과 conservation만 남긴다.
9. peak memory는 parent가 각 fresh worker의 Windows `PeakWorkingSetSize`를 수집해 판정한다.
10. base summary 전체가 필요한 동안의 temp gate는 theoretical row bound에서 다시 고정해야 한다.
    기존 256 MiB 수치는 실행 전에 폐기한다. 결과를 본 뒤 바꾸는 것은 금지한다.

## lineage·정확성 경계

- 재사용 가능: DSW의 MSB-first bit 방출 의미, final packing schema, reference 11-array hashes.
- 재사용 금지: `g713.train_tables_variable`, `DSW.main`, `ELCC.write_external`.
- chunk worker마다 cache prefix를 다시 읽거나 chunk frequency로 code table을 다시 만들면 canonical
  bitstream이 아니므로 즉시 실패다.
- chunk 사이 padding, separator, reset bit를 넣으면 즉시 실패다.
- `long_keys/zero/one`에는 total=1 row가 반드시 남아야 한다.

## 총시스템 가치 감사

DCL은 Write/Compose의 exactness와 memory를 다룰 뿐, 현재 가장 큰 inference 병목을 해결하지 않는다.

- drop-free DSW -> legal GLIM BPC 경로는 조립 가능하다.
- 현재 SDTL read 실험은 key membership/count lookup뿐이며, rolling state, fallback,
  legal-character normalization과 generation runtime은 없다.
- 현재 legal projection은 문자 위치당 ledger probability lookup 77,252회와 terminal normalization
  순회 33,555회를 요구한다.
- 1M T64 BPC baseline은 있으나 같은 1M T64 checkpoint가 없어 speed/energy/bytes의 matched 비교는
  아직 불가능하다.

따라서 DCL 1M이 통과해도 자동으로 10M을 열지 않는다. 먼저 drop-free BPC와 DSW-equivalent SDTL
scorer를 만든 뒤, total bytes와 같은 장치 batch1 chars/s/joule-per-char를 비교해야 한다.

## 다음 허용 단계

정적 V2 사전등록을 새 파일로 잠근 뒤 사용자에게 `코드 작성` 승인을 별도로 요청한다. 기존 V1
명령의 실행 승인은 요청하지 않는다.
