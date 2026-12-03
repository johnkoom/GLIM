# GLIM4-A/PCL TRUE 1M 사전등록

날짜: 2026-08-31  
상태: `PAUSED__BLOCKED_GENERIC_BIT_HYPOTHESIS`

## 2026-08-31 사용자 규칙 반영

사용자는 모든 GLIM 가설이 임의 비트열이 아니라 **한글 글자의 내부 구조가 비트화된 실행어**에서
출발해야 한다고 잠갔다. PCL의 Patricia Writer는 canonical GLIM stream을 손실 없이 저장하지만,
초성·중성·종성, 부분주소, 글자경계 또는 합법 choice를 Writer 연산에 인과적으로 사용하지 않는다.

따라서 PCL은 generic exact 저장·컴파일러 부품으로는 유효하지만 GLIM 핵심 알고리즘 가설로는
`BLOCKED_GENERIC_BIT_HYPOTHESIS`다. 코드 작성과 TRUE 1M 실행을 열지 않는다. 다시 열려면 단순히
입력 이름을 한글로 바꾸는 것이 아니라, 한글 글자 구조가 State/Write/Compose/Read를 실제로 바꾸고
matched TRUE/SHUFFLE/TOKEN 차이를 예측하는 새 비동형 메커니즘이 먼저 필요하다.

## 판정

`BLOCKED_GENERIC_BIT_HYPOTHESIS__VALID_COMPILER_COMPONENT_ONLY`

사용자는 DCL V2 1M 실행과 이후 자동 진행을 명시 승인했지만, 뒤이어 모든 가설에 한글 글자 구조
출발 관문을 추가했다. 최신 규칙이 우선하므로 기존 자동 실행 범위는 PCL에 적용하지 않는다.
사전등록, 실패 봉인, 동일 가설 재시도 금지는 그대로 유지한다.

## 사용자 GOAL 잠금

```text
GLIM bit 구조장부를 포함한 총시스템으로 Transformer T64 대비
품질, 총 배포용량, end-to-end 속도, joule/character를 개선한다.

PCL의 범위:
  DCL V2가 메모리 때문에 도달하지 못한 drop-free exact Write와
  associative Compose의 TRUE 1M 공학 검증.

PCL이 주장하지 않는 것:
  새 의미 알고리즘, BPC 향상, inference 가속, T64 승리, 10M 허가.
```

## 실패원인에서 도출한 새 불변량

DCL V2는 raw `(context64,target)` 배열과 sort/run 중간배열 때문에 첫 physical worker가
448 MiB Job hard limit를 `163,840 B` 넘겨 봉인됐다. PCL은 event 배열을 줄이거나 sort 노브를
바꾸지 않는다. event 배열과 sort 자체를 없앤다.

physical `State(X)`의 long 장부는 다음 MSB Patricia counter다.

```text
leaf:     exact uint64 context key + uint32 zero/one count
internal: most-significant differing bit + exact child references
invariant: critical-bit index strictly increases on every root-to-leaf path
```

각 새 key는 기존 leaf와 가장 높은 상이 bit에 새 internal node 하나를 삽입한다. 같은 key는 leaf
count만 올린다. 따라서 충돌, probe cap, drop, raw event list가 없다. left-first traversal은 key의
엄격한 uint64 오름차순이며 sort 없이 canonical row stream을 만든다.

`Compose`는 DCL V2에서 수학적으로 고정한 boundary correction을 그대로 사용한다.

```text
C_k(A || B) = C_k(A) + C_k(B) + Cross_k(A,B)
```

즉 성공한 exact boundary 대수와 lazy merge는 보존하고, 실제 실패원인인 physical Writer live-state만
비동형 구조로 교체한다.

## 계보·중복 감사

- GLIM3 336P Patricia: 고정 30K 어휘 GLIM 주소를 출력확률로 분해하는 정적 어휘나무다.
- GLIM3 373Q Patricia: 11,172 출력기호의 고정 decision path 비교다.
- GLIM3 618 BinaryTrie: 귀납된 predictive state의 출력코드 확률분해다.
- GLIM4-01 word-path tries: 단어 내부/구간 경로를 순차 확장하는 예측기이며 일부는 node cap과
  overflow를 허용한다.
- DSW/DSRW/BSEW: raw event materialization 뒤 전역 또는 rail/bucket sort/run을 한다.
- ELCC hash: fixed-capacity hash/probe이며 collision/drop 경로가 있다.

PCL은 처음 세 계열처럼 출력어휘를 분해하지 않고, 관측 corpus의 모든 order64 context key를
동적으로 exact 집계한다. DSW 계열처럼 event를 저장·정렬하지 않고 ELCC처럼 collision/probe cap도
없다. 다만 generic Patricia 자료구조 자체를 GLIM 발명으로 주장하지 않는다.

Cycle54/92의 exact sparse-membership 정보하한은 그대로 적용된다. PCL은 최종 장부 35.7 MB를
마법처럼 줄이는 후보가 아니라 build peak를 줄이는 compiler Writer다.

## 고정 입력과 의존성

- Python: `D:\글림파일들\.python312\python.exe`
- cache: `GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz`
- cache SHA-256: `ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015`
- train chars: `1,000,000`
- train raw SHA-256: `20c79a357a67b61f515ef4fd2801b42aad7dde38d02d2e18f117b8388a6f1c98`
- codes raw SHA-256: `10128558b155e47597706525e78dcf032a20bc97920c366c8c4f627ab9843417`
- lengths raw SHA-256: `fe366eafbe644a08ffd1adf685aef64b4c2f168ef737a493a9770f217f3dda4a`
- sealed DCL V2 helper source SHA-256:
  `2372454c04db2b539a197eaef06b4f5890958085591611cf8fbb46d442fe90f1`
- DSW reference source/result/manifest SHA는 DCL V2 사전등록과 동일하게 고정한다.

봉인된 DCL V2 파일은 수정하거나 실행하지 않는다. input extraction, descriptor, boundary Compose,
lazy merge, exact DSW comparison처럼 실패원인이 아닌 검증 부품만 import한다. 새 실행 entrypoint와
Writer는 별도 파일이다.

## 분할과 State/Write/Compose/Read/Credit/LegalOutput

분할은 DCL V2와 동일하다.

```text
logical: [0,250K), [250K,500K), [500K,750K), [750K,1M)
physical: EVENT_CAP=3,000,000, 문자경계 greedy cut, N<=10
```

- `State`: Patricia long counter + dense order20 counter + head/tail64 + global count + provenance.
- `Write`: canonical GLIM code bits를 MSB-first 한 번 흘리며 context64 leaf count를 즉시 갱신한다.
- `Compose`: DCL boundary correction과 sorted lazy union이다.
- `Read`: 이번 판에서는 DSW 11-array byte-exact 산출까지만 검증한다.
- `Credit`: exactness, peak memory, elapsed, temp/write byte gate다. BPC credit은 다음 단계다.
- `LegalOutput`: canonical TRUE code table과 기존 legal-output 계약을 변경하지 않는다.

## 정적 메모리 상한

physical long events `E <= 3,000,000`에서 최대 unique도 `E`다.

```text
leaf keys uint64                         8E
leaf zero/one uint32                     8E
internal child0/child1 int32             8E
internal critical-bit uint8              1E
in-order leaf references int32            4E
--------------------------------------------
Patricia maximum                        29E = 87,000,000 B
dense short zero/one uint32                  8,388,608 B
```

raw key event array, target event array, argsort index, sorted copy, run-start array는 0 byte다. Runner 한
process 안에서 physical chunk를 직렬 처리해 parent+worker Python/Numba runtime 중복도 없앤다.

Job hard limit, combined peak, temp, write, elapsed gate는 DCL V2와 동일하게 유지한다.

## 고정 microaudit

1. exact duplicate count, key `0`, `2^64-1`, MSB/LSB 경계.
2. ascending, descending, bit-reversal, deterministic random insertion order.
3. Python/NumPy exact oracle와 sorted `(key,zero,one)` 일치.
4. `internal_count = leaf_count-1`, strictly increasing inorder, count conservation.
5. 같은 multiset의 insertion permutation이 동일 canonical rows를 생성.
6. DCL V2의 order20/64 2-segment 및 3-segment Compose microaudit를 그대로 통과.

## natural TRUE 1M 성공 gate

1. DSW reference 11개 배열 dtype/shape/raw bytes/file SHA가 모두 동일.
2. Catalan 5개 Compose의 full-state SHA와 conservation이 동일.
3. `train_bits=20,535,265`, long events `20,535,201`, short events `20,535,245`.
4. unique `5,458,669`, singleton `3,184,324`, live `2,274,345`, overflow `0`.
5. deployed bytes `35,698,557`, raw array bytes `35,697,149`.
6. dropped events, collision, probe cap, raw external event bytes, raw in-memory event array가 모두 `0`.
7. 모든 physical tree의 inorder가 strictly increasing이고 event conservation exact.
8. physical chunk 범위, input SHA, codes/lengths SHA가 고정 계약과 일치.
9. serialize 전후 full state SHA, unique, singleton, event sum이 동일.
10. Job peak `<469,762,048 B`, supervisor+Job peak `<536,870,912 B`.
11. simultaneous temp `<=469,762,048 B`, cumulative write `<=536,870,912 B`.
12. cache 검증부터 exact compare까지 `<=60 s`, GPU `0`.

한 항목이라도 실패하면 `PCL_TRUE_1M_CLOSED`이며 같은 코드 재실행, chunk cap/Job gate/time gate 상향,
Patricia node dtype·traversal buffer의 사후 조정을 금지한다.

## 고정 파일과 명령

- code: `GLIM4_A_PCL_TRUE_1M.py`
- output: `GLIM4_A_PCL_TRUE_1M_20260831`
- result: `GLIM4_A_PCL_TRUE_1M_RESULT_20260831.json`

```powershell
& 'D:\글림파일들\.python312\python.exe' -X utf8 `
  'D:\글림파일들\GLIM4_A_PCL_TRUE_1M.py' `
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
  --output 'D:\글림파일들\GLIM4_A_PCL_TRUE_1M_20260831' `
  --result 'D:\글림파일들\GLIM4_A_PCL_TRUE_1M_RESULT_20260831.json'
```

## 다음 단계 경계

PCL PASS는 exact compiler Writer 관문만 연다. 그다음은 고정 validation head의 drop-free legal BPC,
장문맥·합성 반증, 대칭 total bytes, 같은 장치 chars/s와 J/char 순서다. 한 축이라도 미측정이면 T64
승리나 10M을 선언하지 않는다.
