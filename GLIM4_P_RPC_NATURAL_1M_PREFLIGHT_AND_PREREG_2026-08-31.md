# GLIM4-P/RPC 자연 1M full-loop preflight 및 사전등록

날짜: 2026-08-31  
판정: `READY_FOR_APPROVAL__NATURAL_1M_CODE_AND_CPU_ONLY`

## 1. 사용자 지시 잠금

```text
목표:
  말뭉치 관계빈도를 비벡터로 Write·Compose·Read하고 canonical 한글 GLIM 실행을
  raw-character LegalOutput까지 보존하는 완성 루프를 만든 뒤 1M→100M을 검증한다.
반드시 지킬 것:
  한글 C/J/T codeword·글자경계·합법 choice를 끝까지 유지한다.
  generic relation 이득과 GLIM 고유 이득을 분리한다.
  장부·parameter·working set을 분리 회계한다.
하면 안 되는 것:
  RFL codec 노브, DCL V2/HCTW/ELCC, suffix/cache 수리판을 다시 열지 않는다.
  기존 40M fallback을 1M에 붙이지 않는다.
  한 점 결과를 scale 또는 Transformer 승리로 확대하지 않는다.
이번에 허가된 범위:
  자연 1M 코드·CPU 실행안의 감사와 사전등록까지. 코드 작성·자연 실행·GPU는 미승인.
```

## 2. 활성 GOAL 카드

```text
활성 GOAL 원문:
  runtime에 보존된 canonical GLIM 관계장부 full-system 목표와 GLIM_DEFAULT_GOAL.md.
현재 미해결 병목:
  RFL의 관계사건 양성을 모든 validation symbol의 raw likelihood와 legal generation으로
  연결한 자연 full-loop가 없다.
직접 메커니즘:
  train-only unigram·d1·d2 word distribution을 GLIM word-program prefix mass로 읽고,
  동일 규모 GLIM4-01 bitflow fallback과 exact latent mixture로 결합한다.
직접 측정값:
  200,000/200,000 scored symbol, mass/path/Compose 오차, raw BPC 분해,
  relation delta, bytes, build/read/scoring 시간, peak working set.
성공 시 달라지는 것:
  부품 점수가 아니라 Write→Compose→Read→LegalOutput 자연 기준선 하나가 생긴다.
범위 이탈 방지:
  새 응용·새 corpus·외부 model 없이 같은 frozen cache와 최종 목표 지표만 쓴다.
```

## 3. 성공 원리와 계보 환원

보존하는 양성은 세 가지다.

1. RFL의 완전 단어 d1 relation count는 unigram보다 예측정보가 있었다.
2. GLIM4-01은 raw executable bitflow와 합법 문자 공동분포를 이미 통과했다.
3. adapter toy는 word/ESC mixture, 경로곱, RESET/OOV, 2·3분할 Compose를 20/20 통과했다.

인과 사슬:

```text
말뭉치 관계 count의 국소 양성
-> full raw-text에서 누락 없는 검증이 아직 없음
-> exact relation pi와 동일 규모 bitflow q를 latent branch로 결합
-> 모든 cache symbol likelihood와 legal generation을 한 루프로 측정
-> U 대비 relation delta와 GLIM 비용·OOV 귀속을 분리
-> correctness 또는 relation 정보가 없으면 scale 진입 중단
```

이 후보는 log-linear backoff LM, prefix interval, word/character mixture라는 알려진 부품의 통합 기준선이다.
새 의미수학이나 고정크기 사고상태로 주장하지 않는다.

```text
가장 가까운 과거 계열:
  RFL relation oracle + GLIM4-01 executable fallback.
같은 부분:
  d1/d2 count와 order20/64 bit table.
과거 결손:
  RFL은 31,810 relation pair만 점수화했고 OOV 철자·비한글·첫 단어를 점수화하지 않았다.
비동형 차이:
  200,000 cache symbol 전부에 exact word/ESC surface likelihood를 부여한다.
코드 전 반례:
  representation invariance, separator 조건부확률, OOV/RESET, scored-count를 toy에서 통과했다.
재시험이 아닌 근거:
  RFL ordering/reference/codec을 바꾸지 않고 논리 count의 아직 측정되지 않은 full likelihood만 닫는다.
```

## 4. 한글 구조·형식·공학 카드

```text
원래 한글 사건:
  cache의 한글 음절 하나와 초성·중성·종성 합법 조립 codeword.
사용하는 구조:
  canonical character program, character boundary, word-program prefix, legal terminal.
State:
  GLIM4-01 q table, GLIM word trie/rank, unigram+d1+d2 CSR, 최근 두 lexical slot.
Write:
  surface word 전체 program을 주소로 successor count를 쓰며 C/J/T 모양에서 의미 edge를 만들지 않는다.
Compose:
  RESET/OOV를 구분한 relation count와 경계 head/tail을 2·3·5분할에서 exact 합성한다.
Read:
  sparse d1/d2 log-odds word mass를 GLIM prefix interval로 읽는다.
Credit:
  count와 train-only raw-likelihood scalar a,b만 갱신한다.
LegalOutput:
  GLIM4-01의 11,185 legal character q와 known-word/ESC 질량을 합 1로 결합한다.
generic 부분:
  relation count, smoothing, log-linear 결합, latent word/character mixture.
GLIM 고유 후보:
  C/J/T word-program range, executable bitflow fallback, legal OOV 조립, 실행 총비용.
미확인:
  GLIM OOV·총비용 우위, scale, Transformer 경쟁력.
```

known-word likelihood는 표현 불변이므로 이 실행에서 GLIM known-word 품질이득을 주장하지 않는다.

## 5. 실제 입력 preflight 교정

### 5.1 cache symbol과 문자열 길이

vocabulary의 `<unk>`는 Python 문자열 길이 5지만 model symbol은 하나다. frozen last-200K에는 `<unk>`가
한 번 있어 문자열로 join하면 200,004가 된다. 자연 scorer는 문자열을 재분해하지 않고 cache ID를 직접
순회해 정확히 `200,000` symbol을 한 번씩 점수화한다.

```text
cache SHA-256:
  ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015
train[:900K] int32 raw-bytes SHA-256:
  d23058166b94cf7246cb9f6b44a35f396e335146cf150340826864b9ca13d265
train[900K:1M] int32 raw-bytes SHA-256:
  62d22b066edafd003dd3555ff5d7bf169bb81ea0d61d65e054afd48963cd03c0
train[:1M] int32 raw-bytes SHA-256:
  20c79a357a67b61f515ef4fd2801b42aad7dde38d02d2e18f117b8388a6f1c98
val[-200K:] int32 raw-bytes SHA-256:
  092f165149bacc6fa3cf4564df403e46446b90d508c42c7ae330c517cf32c39c
vocabulary NUL-text SHA-256:
  c8555fa2145dc2ce6375a2243df5b29864ad5d60e98320db4426ffd8819e951f
```

### 5.2 scale 누출 방지

- calibration: `train[:900K]` state로 `train[900K:1M]` 100K를 cold-start 점수화한다.
- final: `train[:1M]` state를 새로 만들고 `val[-200K:]`를 cold-start 점수화한다.
- 40M checkpoint는 읽지 않는다.
- vocabulary도 calibration은 first-900K, final은 first-1M에서 각각 만든다.

### 5.3 Compose 범위 교정

GLIM4-01의 physical open-address hash는 insertion-order 의존 drop이 있어 segmented table merge와 direct table이
exact하다고 주장할 수 없다. DCL V2/HCTW 수리판도 열지 않는다. 이번 exact Compose gate는 목표의
`corpus relation ledger`에만 적용한다. fallback은 검증된 sequential builder로 만들고 hash drop rate를 별도
공학 수치로 보고한다.

## 6. 고정 알고리즘

### relation distribution

unigram+ESC는 KT 0.5를 쓴다. distance row `j`는 기존 RFL 상수 `lambda=8`로 backoff한다.

```text
p_j(y) = [count_j(y) + 8*p_U(y)] / [row_total_j + 8]

p_ab(y) proportional to
  p_U(y) * [p_d1(y)/p_U(y)]^a * [p_d2(y)/p_U(y)]^b
```

row union 밖은 각 likelihood ratio가 상수라서 unigram prefix sum과 sparse union adjustment만으로 exact
normalization/range mass를 계산한다. `a,b>=0`는 SciPy L-BFGS-B 한 번으로 calibration 100K의 exact
adapter raw loss를 최소화한다. 초기값 `(1,1)`, 별도 seed·grid·validation tuning은 없다.

평가 arm:

```text
U, D1_ARITH, D1_LOG, D1_D2_LOG
```

JOINT2와 104F transfer는 첫 기준루프에서 제외한다.

### raw q 계산

- table bits `24`, g713 sequential direct builder 그대로 사용.
- legal trie: `11,185` terminal, `77,253` node.
- 각 slice의 pre-character rolling state를 먼저 계산하고 8 CPU thread에서 position별 legal normalization을
  독립 계산한다.
- 결과는 actual target `q`, `Q_H`, `Q_N`, normalization error이며 q-state는 실제 cache symbol마다 전진한다.

### staged memory

relation build와 fallback build/score를 동시에 Python object 상태로 유지하지 않는다.

```text
relation build -> compact CSR 저장 -> 해제
fallback dense hash build -> q trace와 checkpoint 저장 -> 해제
compact relation + q trace load -> adapter score/generation
```

2^24 fallback dense array의 정적 크기는 `293,601,280 B = 280 MiB`다. 입력 NPZ의 400MB train member는
전체 load하지 않고 zip member에서 필요한 prefix만 읽는다.

## 7. 고정 gate와 판정

### 즉시 중단 — `FATAL_IMPLEMENTATION`

- input/slice hash 불일치
- 기존 adapter regression 20개 중 하나 실패
- GLIM character/word roundtrip 오류
- relation direct 대 2·3·5 Compose count 불일치
- q 또는 adapter probability mass error `>1e-10`
- fixed-q 표현 known-word probability/NLL 오차 `>1e-12`
- scored validation symbols가 `200,000`이 아님
- nonfinite 또는 nonpositive target probability
- loss partition 합 오차 `>1e-9 bits`
- greedy/sampled 각 64-symbol generation의 legal rate가 1이 아님

### 부품 판정 — 전체 구현 실패로 확대하지 않음

```text
Delta_relation = BPC(U) - BPC(D1_D2_LOG)
Delta_d1       = BPC(U) - BPC(D1_LOG)
Delta_d2       = BPC(D1_LOG) - BPC(D1_D2_LOG)
```

- 각 delta의 부호를 `LOCAL_POSITIVE/LOCAL_NEGATIVE`로 기록한다.
- correctness가 통과해도 이 실행만으로 GLIM 소유권이나 scale 후보가 되지 않는다.
- 1M matched native-q/engineering control은 별도 다음 gate다.

### 자원 gate

- supervisor peak working set hard stop: `1,342,177,280 B` (1.25 GiB)
- wall-time hard stop: `10,800 s` (3시간)
- artifact hard limit: `536,870,912 B` (512 MiB)
- 초과는 `LOCAL_FAIL_RESOURCE`이며 관계수학 전체 실패로 확대하지 않는다.

## 8. 계산량과 자원

```text
CPU logical processors: 12, 고정 사용 thread: 8
현재 available RAM: 약 4.8 GiB
D: free: 약 77.55 GiB
GPU: 0회
calibration+validation legal-trie node visits: 23,175,900,000
기존 1M/1,024 projection 단순 선형 환산: 약 100.4분
8-thread 구현 예상: 20~90분
hard stop: 3시간
```

병렬 효율은 아직 미확인이므로 20~90분을 성능 보장으로 쓰지 않는다.

## 9. 정확한 승인 대상

판정:

```text
READY_FOR_APPROVAL__NATURAL_1M_CODE_AND_CPU_ONLY
```

실행할 정확한 명령:

```powershell
& 'D:\글림파일들\.python312\python.exe' -X utf8 `
  'D:\글림파일들\GLIM4_P_RPC_NATURAL_1M_FULL_LOOP.py' `
  --cache 'D:\글림파일들\GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz' `
  --train-symbols 1000000 `
  --calibration-symbols 100000 `
  --validation-symbols 200000 `
  --table-bits 24 `
  --threads 8 `
  --max-peak-working-set-bytes 1342177280 `
  --max-wall-seconds 10800 `
  --artifact-dir 'D:\글림파일들\GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_ARTIFACTS_20260831' `
  --result 'D:\글림파일들\GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_RESULT_20260831.json'
```

생성될 산출물:

```text
GLIM4_P_RPC_NATURAL_1M_FULL_LOOP.py
GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_ARTIFACTS_20260831\...
GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_RESULT_20260831.json
GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_VERDICT_2026-08-31.md
```

승인 문구: `RPC natural 1M full-loop 코드·CPU 승인`

승인 전에는 코드 작성, 자연 1M 실행, GPU 호출을 하지 않는다.
