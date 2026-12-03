# GLIM4-A/HCTW 가설 감사

날짜: 2026-08-31  
이름: `HCTW` — Hangul Character-Transposed Writer  
판정: `SURVIVES_LINEAGE_AS_GLIM_STRUCTURAL_COMPILER_WRITER__NOT_A_CORE_PREDICTOR`

```text
CODE = NOT_WRITTEN
CPU_RUN = NOT_RUN
GPU_RUN = NOT_RUN
READY_FOR_PREREG = YES
READY_FOR_CODE_OR_RUN = NO
```

## 출발점

DCL V2의 수학적 `Compose`는 반증되지 않았다. 실제 실패는 첫 physical worker가 raw
`(context64,target)` 사건 배열과 sort scratch를 동시에 만들며 448 MiB Job gate를
`163,840 B` 넘은 것이다. PCL은 event 배열을 Patricia tree로 바꾸지만 한글 내부구조를
Writer 연산에 쓰지 않아 최신 사용자 규칙에서 `BLOCKED_GENERIC_BIT_HYPOTHESIS`가 됐다.

HCTW는 임의 bitstream에서 출발하지 않는다. 입력 단위는 canonical GLIM으로 가역 부호화된
한글 글자이고, 각 글자의 초성·중성·종성 실행 프로그램, 글자경계, codeword 길이와 prefix를
Writer가 직접 사용한다.

## 새 Write 불변량

글자 `c_i`의 canonical codeword를 `b_(i,0)..b_(i,l_i-1)`, 글자 시작 직전의 최근 64 bit를
`s_i`, codeword의 앞 `j` bit를 `prefix_j(c_i)`라 두면 글자 내부 `j`번째 bit 사건은 정확히
다음과 같다.

```text
x_(i,j) = ((s_i << j) | prefix_j(c_i)) mod 2^64
y_(i,j) = b_(i,j)
```

현재 고정 cache에서 `5 <= l_i <= 49`다. 기존 Writer는 글자 순서로 모든 bit 사건을 한꺼번에
방출했다. HCTW는 순서를 전치한다.

```text
for j = 0..48:
    모든 글자 i 중 l_i > j인 사건만 생성
    y=0 rail과 y=1 rail의 uint64 key를 각각 in-place sort
    target과 depth는 파일 namespace로 두고 sorted raw-key run을 즉시 배출
```

한 stripe에는 글자당 사건이 최대 하나이므로 live event 수는 `sum_i l_i`가 아니라 글자 수
`N` 이하이다. 임의로 경계 없는 binary stream에는 이 상한이 없다. canonical 한글 codeword의
경계와 유한 실행길이가 peak memory를 직접 바꾸는 인과요소다.

## 여섯 메커니즘

```text
State:
  canonical C/J/T program compiler
  + 글자경계 직전 rolling20/64 state
  + depth/target-striped sorted raw-key runs
  + head/tail64, bit length, provenance.

Write(address,value):
  첫 pass에서 각 글자경계의 s_i를 계산한다.
  둘째 pass에서 canonical program을 j단계까지만 실행해 x_(i,j), y_(i,j)를 생성하고
  stripe별로 exact in-place sort한다. 모든 stripe를 합친 raw event array는 만들지 않는다.
  Read용 leaf iterator가 stripe들을 merge하면서 같은 key의 zero/one multiplicity를 센다.

Compose(S_A,S_B):
  DCL의 검증 대상 식을 그대로 쓴다.
  C_k(A++B) = C_k(A) + C_k(B) + Cross_k(A,B).
  raw count state에서 합성하고 singleton 삭제와 value packing은 freeze 뒤에만 한다.

Read(query,state):
  HCTW는 예측함수를 바꾸지 않는다. 최종 count는 SDTL/RPPER의 기존 exact Read로 넘긴다.

Credit:
  DSW 11-array byte exactness, event conservation, Catalan Compose hash,
  peak RAM, temp/write bytes, elapsed만 판정한다. BPC 이득을 주장하지 않는다.

LegalOutput:
  canonical GLIM compiler와 기존 legal terminal normalization을 그대로 유지한다.
```

## 한글 구조와 generic 부분 분리

```text
generic:
  두 rail sort/run, k-way merge, boundary Cross, SDTL/RPPER backend.

한글 구조가 실제로 바꾸는 연산:
  글자경계가 모든 bit 사건을 최대 49개의 character-depth stripe로 분해한다.
  각 stripe의 주소는 canonical C/J/T program prefix를 실행해 만든다.
  따라서 peak live 사건 수가 bit 수가 아니라 글자 수로 제한된다.

주장하지 않는 것:
  sort 자체가 GLIM 발명이다.
  TOKEN/SHUFFLE은 같은 전치 Writer를 쓸 수 없다.
  HCTW가 BPC, 의미, 장거리 관계를 개선한다.
```

matched TOKEN/SHUFFLE에도 같은 codeword-length budget과 같은 Writer를 준다. TRUE 고유성은
동일 Writer에서 canonical program이 실제 build bytes/time을 controls보다 줄이는 경우에만 인정한다.
그 차이가 없더라도 HCTW는 GLIM-C/A compiler 부품일 뿐 GLIM 핵심 예측기관으로 승격하지 않는다.

## 계보 비중복

| 계열 | 기존 live-state | HCTW 차이 |
|---|---|---|
| DSW | 약 2,053만 전체 사건 + global sort | depth당 최대 N 사건 |
| DSRW | 전체 사건을 target 두 rail로 분할 | rail 전에 character-depth로 전치 |
| BSEW | 전체 사건을 target/high8 shard로 외장화 | 한글 글자경계가 shard 상한을 결정 |
| DCL V2 | 최대 300만 bit-event chunk + argsort | bit-event cap 없이 최대 25만 character stripe |
| PCL | streaming generic Patricia node | Patricia와 all-event tree가 없음 |
| PC-FCEL | parser q로 frozen value codec을 lift | q-count를 저장하지 않고 원 count만 생성 |

이 차이는 event cap, Job gate, merge buffer를 조정한 DCL 수리판이 아니다. loop order와 Writer의
최대 live-state 변수가 `bit events`에서 `Hangul characters`로 바뀐다.

## 정적 자원 경계

논리 segment당 최대 `250,000` 글자를 유지하면 한 stripe의 target 양 rail을 합친 key 수는
최대 `250,000`개다.

```text
boundary rolling64                         <=  8N
temporary stripe keys, two rails total    <=  8N
sorted copies and run/count scratch        <= 24N
train ids                                  <=  4N
dense order20 rails                         = 8,388,608 B
```

`N=250,000`에서 명시 배열은 약 19 MiB 이하다. Python/NumPy runtime은 별도 실측한다.
target과 depth를 파일 namespace로 두므로 최악의 long-run payload는 기존 1M 사건 수
`20,535,201 * 8 = 164,281,608 B`다. leaf/Compose는 이 run을 lazy merge하며 중간 segment
count 파일을 쓰지 않는다. final DSW artifact `35,698,557 B`, 네 order20 summary, staging을
더해도 448 MiB temp와 512 MiB cumulative-write gate 아래에 정적 여유가 있다. 실제 prereg에서는
파일 header, merge buffer, result/manifest까지 byte 단위로 다시 잠가야 한다.

## 반증 관문

코드 전에 다음을 고정해야 한다.

1. canonical code table은 full bit lookup만 하지 않고 C/J/T 실행 결과와 byte-exact 일치해야 한다.
2. scalar toy에서 occurrence-major 직접 Write와 depth-transposed Write가 order20/64 전수 exact여야 한다.
3. leading zero, 길이 5/20/21/48/49, segment 첫 64 bit, key 0과 `2^64-1`을 포함한다.
4. DCL microaudit의 2/3 segment와 Catalan 5개 Compose를 그대로 통과한다.
5. natural TRUE 1M에서 DSW 11-array, counts, hashes, event 수가 byte-exact여야 한다.
6. all-bit raw event array, Patricia node, collision, probe cap, dropped event가 모두 0이어야 한다.
7. Job peak `<469,762,048 B`, combined peak `<536,870,912 B`, temp `<469,762,048 B`,
   cumulative write `<536,870,912 B`, elapsed `<=60 s`, GPU 0을 유지한다.
8. 하나라도 실패하면 depth block, segment 크기, sort 종류, time/RAM gate를 바꿔 재실행하지 않는다.

## 최종 판정

```text
맞음:
  한글 글자경계와 canonical program prefix를 이용하면 exact bit 사건 생성을
  글자수-bounded stripe로 전치할 수 있다.
  이는 DCL V2의 all-event live-state와 PCL의 generic Patricia를 모두 피한다.

틀림:
  HCTW가 새 의미·장거리 예측 알고리즘이다.
  HCTW PASS만으로 T64 승리나 10M을 열 수 있다.

미확인:
  실제 Python/NumPy peak와 60초 gate.
  natural 1M Compose/DSW exactness.
  TRUE가 matched controls보다 build bytes/time에서 고유하게 유리한가.
```

HCTW는 최신 사용자 규칙을 통과하는 첫 후속 **구조 Writer 가설**이다. 다만 GLIM 기본 GOAL의
동적 의미·문맥 관계 `Read`를 해결하지 않으므로 core predictor 후보로 과장하지 않는다.
