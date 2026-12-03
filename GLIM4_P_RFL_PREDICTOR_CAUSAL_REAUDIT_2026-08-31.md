# GLIM4-P/RFL 예측원인 재감사

날짜: 2026-08-31  
판정: `D1_RELATION_PLUS_UNIGRAM_POSITIVE__TRANSFER_LIKELIHOOD_NEGATIVE__JOINT_CONTEXT_MISSING`

## 왜 다시 봤나

RFL의 Bayes Read는 exact relation과 104F/I transfer를 섞어 raw-char 환산 `+0.210332 BPC`를 냈다.
하지만 transfer index가 덮은 word는 68,719개 중 245개뿐이었다. transfer row가 없는 곳에서는 해당 expert가
그냥 unigram으로 돌아가므로, 이득 주체를 pointer relation이라고 부를 수 없었다.

## 같은 split의 원인분리

기존 RFL과 같은 1M train, 100K calibration, last-200K validation에서 기존 함수를 변경하지 않고
post-hoc 확률만 분해했다.

### 기존 31,810 relation-pair 범위

| 모델 | raw-char 환산 BPC |
|---|---:|
| exact d1 row | 2.4890274873 |
| exact + 104F transfer | 2.2786954990 |
| exact + unigram | **2.2722091623** |

```text
exact+transfer gain vs exact   +0.2103319883
exact+unigram gain vs exact    +0.2168183251
transfer incremental gain      -0.0064863367
```

pointer가 실제 존재한 validation pair는 1,064개, 전체의 `3.3449%`였다. 그 pair의 NLL도

```text
exact                         13,940.326 bits
exact+transfer                14,163.235 bits
exact+unigram                 12,833.840 bits
```

로 transfer 혼합이 나빴다. 따라서 `+0.210332`를 104F/I 관계전이의 likelihood 이득이라고 해석하면 틀리다.

### 모든 48,981 word event 범위

문장 첫 word와 context miss도 unigram으로 점수화해 word event 전체를 다시 분해했다. OOV는 여전히 ESC
한 사건이므로 full raw-character BPC는 아니다.

| 모델 | raw-char 환산 BPC |
|---|---:|
| unigram | 3.6238892271 |
| d1 exact only | 3.7596201465 |
| d2 skip exact only | 3.9004379355 |
| d1 exact + unigram | **3.5428018214** |
| d1+unigram + d2 skip | **3.5418520413** |

```text
d1+unigram gain vs unigram       +0.0810874056
d2 skip incremental gain          +0.0009497801
calibrated d1 weight               0.2072213
calibrated d2-skip weight          0.0114222
```

d1 relation count는 적절한 unigram backoff와 함께 실제 예측정보를 추가했다. 반면 d2를 독립 expert로
평균내는 효과는 매우 작았다.

## 근본 원인

RFL distance-2 lane은 `w[t-2] -> w[t]`만 저장한다. `w[t-2]`와 `w[t-1]`이 함께 어떤 후속을 만드는지
결속하지 않는다.

```text
현재 RFL d2:       Read(w[t-2]) + Read(w[t-1])
필요한 context:    Read((w[t-2], w[t-1]))
```

두 개별 분포를 scalar 평균하면 두 과거 단어의 joint identity를 복원할 수 없다. 이것은 기존 실패사의
`address-value binding` 결손과 같다.

## RPC의 수정된 기본 Read

완성형 RPC의 기본 predictor는 다음 세 층이다.

```text
p0 = unigram + ESC
p1 = exact row[w[t-1]] with p0 backoff
p2 = exact joint row[(w[t-2], w[t-1])] with p1 backoff
```

calibration slice에서 scalar 두 개만 정한다.

```text
p_near = a*p1 + (1-a)*p0
p_rpc  = b*p2 + (1-b)*p_near
```

joint row는 generic word trigram count table이다. 새 의미뇌라고 부르지 않는다. GLIM 소유 후보는 joint key와
target을 canonical word programs로 직접 저장·합성·prefix-range Read하고 legal bit output까지 유지하는
공학·OOV 경로다.

## 104F/I와 d2 skip의 자리

- 104F/I: 후보회수 recall 양성은 보존하지만 probability expert baseline에서는 제외한다.
- d2 skip: `+0.00095`의 작은 국소 양성으로 보존하고 full loop 완성 뒤 optional Read 부품으로만 시험한다.
- 둘 중 하나가 나빠도 d1/joint relation predictor 전체를 죽이지 않는다.

## Compose

joint context count의 exact Compose에는 각 segment의 처음 두 word와 마지막 두 word면 충분하다.

```text
State(A ++ B)
= count_merge(State(A),State(B))
+ replay(last2(A), first2(B))에서 생기는 joint-context successor 사건
```

raw segment 길이에 비례한 boundary 장부는 필요 없다.

## 판정 경계

### 맞음

- d1 relation frequency는 unigram과 섞일 때 word-event 예측을 개선한다.
- 기존 RFL `+0.210332`의 대부분은 generic unigram interpolation이다.
- 104F transfer는 1M likelihood에서 unigram expert보다 나빴다.
- 독립 d2 skip은 joint two-word context를 보존하지 않는다.

### 틀림

- 104F/I가 RFL BPC 이득의 주인이라는 주장.
- d1과 d2 분포를 평균하면 두 단어 관계 binding이 생긴다는 주장.

### 미확인

- exact joint two-word context row가 full raw-character BPC를 개선하는가.
- 그 장부를 canonical GLIM key/order로 저장할 총비용 이득.

## 다음 순서

adapter toy를 먼저 통과해 raw-character scorer를 확정한다. 이후 natural 1M에서 한 번의 full run으로
`unigram -> d1 -> joint2 -> optional d2 skip -> optional transfer`를 동일 확률경로에서 절제한다.

