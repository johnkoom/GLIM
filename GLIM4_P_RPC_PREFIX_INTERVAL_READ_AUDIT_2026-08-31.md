# GLIM4-P/RPC canonical prefix-interval Read 감사

날짜: 2026-08-31  
판정: `VALID_GENERIC_LEXICOGRAPHIC_METHOD__NOT_GLIM_NOVELTY__ENGINEERING_UNVERIFIED`

## 문헌 계보 교정

Roark & Gutkin (SLPAT 2022)은 word LM의 확률을 문자 수준으로 제공하기 위해 다음 방법을 이미 기술한다.

1. lexicon을 lexicographic order로 정렬한다.
2. 현재 문자 prefix와 일치하는 단어들이 만드는 연속 interval을 찾는다.
3. 미리 계산한 누적확률의 차이로 interval 총확률을 읽는다.

원문: https://aclanthology.org/2022.slpat-1.1/

따라서 `사전순 prefix = 단일 interval`과 `prefix-sum 두 번으로 word mass를 character mass로 내림`은
GLIM 고유 알고리즘이 아니다. 아래 증명은 구현 불변식으로는 유효하지만 신규성 증거로는 폐기한다.

GLIM bit order가 추가하는 것은 문자 내부의 초성·중성·종성 경로까지 동일 조회를 연장한다는 점뿐이다.
그러나 임의 binary code tree나 hierarchical softmax도 token을 bit path로 만들 수 있으므로, 이것만으로 GLIM의
성능·저장·속도 우위를 주장할 수 없다. `TOKEN_LEX`뿐 아니라 `ARBITRARY_BINARY_TREE` 또는 길이·깊이가 맞는
control이 필요하다.

## 핵심

RFL relation row의 next-word targets를 canonical GLIM word-program 사전순으로 놓으면, 같은 bit prefix를
가진 모든 target word가 하나의 연속 rank interval을 이룬다. 따라서 word categorical mass를 매번
임시 trie로 복제하지 않고, sparse row의 rank-prefix-sum 두 번으로 현재 GLIM bit prefix의 질량을 읽을 수 있다.

```text
I(u) = [lower_bound(u), lower_bound(u + '2'))
```

word program alphabet은 `0/1`뿐이므로 `'2'`는 prefix `u`로 시작하는 모든 program 뒤의 최소 경계다.
program이 정확히 `u`인 terminal과 `u0...`, `u1...`가 모두 이 구간에 있고, `u`와 처음 다른 bit를 가진
program은 구간 밖이다.

## GLIM 구조가 실제 Read에 들어가는 지점과 한계

`u`는 문자 ID prefix가 아니라 canonical GLIM character programs를 연결한 bit prefix다.

- prefix는 글자경계뿐 아니라 초성·중성·종성 choice 내부에서도 유지된다.
- `u0`과 `u1` 구간질량으로 다음 bit를 직접 정규화할 수 있다.
- legal character terminal에서만 한 글자를 확정한다.
- word terminal mass와 계속되는 word mass를 같은 interval tree에서 분리한다.

즉 GLIM bit는 vector 전처리 뒤 사라지지 않고 relation row의 선택 Read와 최종 출력까지 남는다.
다만 이 사실은 `GLIM을 사용했다`는 소유권 증거일 뿐, generic binary prefix tree보다 낫다는 성능증거는 아니다.

## relation row prefix mass

한 relation expert row `r`의 targets를 canonical rank `j_1<...<j_m`, counts를 `n_i`라 하자.
누적합 `C_k=sum[i<k]n_i`를 저장하면

```text
count_r(u) = C[lower_index(R(u))] - C[lower_index(L(u))]
```

이다. unigram/ESC backoff까지 포함한 normalized prefix mass는

```text
M_r(u) = [count_r(u) + lambda*U(u)] / [total_r + lambda]
```

이고, d1 exact·d1 transfer·d2 exact expert를 scalar로 섞어도 prefix mass는 선형으로 보존된다.

```text
K(u) = b*[a*M_d1(u)+(1-a)*M_transfer(u)] + (1-b)*M_d2(u)
```

따라서 full vocabulary distribution을 펼치지 않고 `K(u0)`, `K(u1)`, terminal mass를 계산할 수 있다.

## 현재 RFL codec과의 차이

기존 RFL codec은 target gap과 count를 varint stream으로 저장하고 row 전체를 복호화한다. cumulative mass와
block skip index가 없으므로 prefix interval을 point/range query하려면 row를 전부 읽어야 한다.

RPC의 논리 Read는 유효하지만 물리 backend에는 다음 중 하나가 필요하다.

1. materialized sorted rank/count와 cumulative sum.
2. 고정 block마다 target rank, byte offset, cumulative count를 저장하는 skip index.
3. SDTL/RPPER처럼 address와 posterior value를 분리한 range-readable codec.

각 방식의 index bytes와 partial decode latency를 총비용에 포함해야 한다. RFL의 1M byte 결과를 그대로
RPC prefix-read 비용이라고 쓰면 틀리다.

### 1M 실제 행 구조와 구현 선택

RFL 결과와 동일 논리행을 다시 세어 현재 밀도를 확인했다.

```text
4개 lane active rows                    250,209
4개 lane edges                         751,360
평균 degree                              3.003

forward d1 degree p50/p95/p99/max        1 / 8 / 31 / 989
forward d2 degree p50/p95/p99/max        1 / 9 / 34 / 1,244
backward d1 degree p50/p95/p99/max       1 / 8 / 29 / 847
backward d2 degree p50/p95/p99/max       1 / 8 / 31 / 1,779

TRUE lexicon/index/payload/total bytes
  466,049 / 501,999 / 2,858,823 / 3,826,891
```

모든 edge에 uint32 cumulative count를 영구 저장하면 `3,005,440 B`가 추가되어 total이
`6,832,331 B`, 현재보다 `78.53%` 커진다. 1M의 평균 degree가 3뿐이므로 이 방식은 틀렸다.

첫 full-loop의 물리 Read는 다음으로 고정한다.

1. word onset에서 필요한 d1·joint2 sparse row만 한 번 복호화한다.
2. 그 작은 row를 canonical target rank 순서의 scratch array와 local cumulative count로 만든다.
3. word가 끝날 때까지 모든 GLIM bit-prefix range query에서 재사용한다.
4. persistent prefix-sum index는 만들지 않고 scratch peak bytes와 build time을 실측한다.

d1의 p95 degree가 8이라 이 선택은 1M에서 합리적이다. 다만 아직 만들지 않은 joint2 row의 degree와
100M 밀도는 미확인이므로 다점에서 persistent block index가 역전되는 시점을 따로 측정한다.

기존 RFL previous-row reference가 적용된 row도 `708 / 250,209 = 0.283%`뿐이었다. 따라서 reference
codec을 핵심 압축원리로 유지하지 않고, exact row decode backend 중 하나로만 남긴다.

## 강한 TOKEN 대조 필요

빈도순 TOKEN만 대조하면 canonical order를 인위적으로 유리하게 만들 수 있다. 일반 문자열 사전순도
character prefix interval을 만들 수 있으므로 `TOKEN_LEX`를 추가해야 한다.

1M 어휘 68,719개에서 실제 order를 읽어 비교한 결과:

```text
canonical GLIM 대 Unicode lexical Spearman rho     0.1681015
평균 절대 rank 차이                                20,840.90
vocabulary 크기로 정규화한 차이                    0.303282
exact rank 일치율                                   0.00291%
인접 word-pair overlap                              46.1247%
```

두 순서는 같지 않지만 인접성의 절반 가까이는 공유한다. 따라서 어느 쪽이 relation compression과
prefix range-read 총비용에서 우수한지는 미확인이다.

### 합법 한글 내부 bit-prefix 전수 감사

11,172개 모든 합법 한글의 canonical GLIM program에서 terminal 전 prefix를 전수 열거했다.

```text
고유 nonterminal GLIM prefix                         66,053
Unicode order에서 단일 interval인 prefix             55.90%
fragmented prefix node                               29,131
Unicode interval run 총수                           114,636
canonical GLIM 1-run 대비 추가 run                    48,583
node당 run 평균 / 중앙 / p95 / 최대                  1.736 / 1 / 4 / 8
prefix 크기 가중 run 평균                            2.816
GLIM code order 대 Unicode order Spearman rho        0.02882
평균 절대 rank 차이                                  3,911.32 / 11,172
```

canonical GLIM order에서는 정의상 모든 bit prefix가 정확히 한 interval이다. Unicode lexical order에서는
GLIM 내부 choice prefix의 `44.10%`가 여러 interval로 갈라진다. 따라서 **같은 GLIM bit-prefix query를**
수행할 때 TOKEN_LEX에는 다중 run이나 secondary index가 필요하다는 구조 차이는 확인됐다.

다만 TOKEN 시스템은 GLIM 내부 bit를 질의하지 않고 character/token을 한 번에 선택할 수 있다. 그러므로
이 결과를 전체 속도·저장 우위로 올려 쓰면 틀리다. RPC가 direct-bit legal execution을 유지할 때의
index 단순화 가설로만 사용하고 end-to-end latency와 총 bytes를 따로 잰다.

최종 matched controls:

```text
TRUE:       canonical GLIM word-program order
SHUFFLE:    빈도·word length·program length matched program permutation
TOKEN_FREQ: 기존 frequency-rank token order
TOKEN_LEX:  Unicode/UTF-8 lexical word order + 같은 prefix query contract
COMMUNITY:  relation graph ordering + 필요한 secondary prefix index 비용
```

모든 arm은 같은 word probabilities를 반환해야 한다. 차이는 bytes, build, range-read latency와
GLIM partial/OOV 경로에서만 허용한다.

## 과거 실험과의 비동형성

- RFL은 canonical order의 graph byte compression을 측정했지만 prefix mass Read에는 쓰지 않았다.
- GLIM4-01은 legal character trie를 읽었지만 corpus word relation mass가 없었다.
- CEPS는 lexical residual을 버리고 program head로 대체했다. RPC는 exact word mass를 한 비트도 버리지 않는다.
- Hamming·부분주소 의미 가설과 달리 prefix interval은 의미유사도를 주장하지 않고 exact set membership만 쓴다.

새 불변량은 다음 한 문장이다.

```text
canonical GLIM program order에서 word-prefix 집합은 연속 interval이며,
relation probability를 바꾸지 않고 exact bit-prefix mass로 range-read할 수 있다.
```

## 주장 경계

### 맞음

- canonical GLIM order의 prefix interval 연속성은 데이터와 무관한 exact 성질이다.
- interval mass는 row prefix sum으로 exact하게 읽을 수 있다.
- 이 경로는 GLIM bit를 relation Read와 legal output까지 보존한다.

### 틀림

- 이것만으로 의미예측 품질이 오른다는 주장.
- 기존 RFL varint codec이 이미 빠른 prefix range-read를 지원한다는 주장.
- TOKEN이 같은 prefix index를 만들 수 없다는 주장.

### 미확인

- TRUE가 TOKEN_LEX보다 총 index+payload bytes가 작은가.
- TRUE range-read가 같은 장치에서 더 빠른가.
- GLIM 내부 C/J/T prefix가 rare/OOV 품질까지 개선하는가.

## 다음 gate

adapter toy에서는 작은 sorted row와 cumulative counts로 `K(u)`, `K(u0)`, `K(u1)`, terminal mass가
dense enumeration과 `1e-12` 이내인지 검사한다. 자연 1M 전에는 새 compressed backend를 만들지 않는다.
