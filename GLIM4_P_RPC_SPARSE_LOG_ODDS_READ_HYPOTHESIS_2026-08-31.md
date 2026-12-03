# GLIM4-P/RPC sparse log-odds relation Read 가설

날짜: 2026-08-31  
판정: `KNOWN_LOG_LINEAR_CORE__GLIM_EXECUTION_COMPOSITION_UNVERIFIED__NO_CODE_NO_RUN`

## 0. 문헌 계보 교정

이 문서의 확률곱과 sparse exact normalization을 새 수학 알고리즘으로 분류했던 것은 틀렸다.

- Heafield et al. (ACL 2016)은 backoff LM들의 log-linear product와 정확 정규화를 이미 다룬다.
- 특히 어느 component에서도 backoff하지 않는 target들의 합집합만 명시적으로 합산하고, 나머지 어휘 질량은
  lower-order background로 한 번에 처리하는 recurrence를 제시한다.
- 따라서 아래 `explicit union + background mass` 식은 그 원리의 더 제한된 특수형이다.

원문: https://aclanthology.org/P16-1083/

남는 연구대상은 확률곱 자체가 아니라 다음 결합의 실효성이다.

1. canonical 한글 GLIM word-program 순서에서 bit prefix가 단일 rank interval이라는 실행 구조.
2. sparse relation mass를 그 interval로 직접 내려 다음 GLIM bit를 읽는 방법.
3. OOV와 구분자를 누락하지 않는 raw-character legal execution.

이 결합도 문헌상 신규라고 주장하지 않는다. 현재 지위는 `GLIM 고유 실행 조립 후보, 성능 미확인`이다.

## 1. 출발 증거

RFL 1M 재감사에서 확인된 것은 다음이다.

- unigram 대비 d1 exact+unigram: `+0.081087 BPC`.
- 독립 d2 scalar mixture의 추가이득: `+0.000950 BPC`.
- 104F transfer는 unigram mixture보다 `-0.006486 BPC`.
- exact joint `(w[t-2],w[t-1])->w[t]` 장부의 92.21%는 관측 1회뿐.
- joint context는 validation word event의 9.17%에서만 재등장했고 정답 support는 1.07%뿐.

따라서 두 과거 단어의 정보를 보존하되 exact joint row를 새로 저장하지 않는 Read가 필요하다.

## 2. 가설

말뭉치 unigram을 `p0(y)`, 직전 단어의 d1 conditional을 `p1(y)`, 두 칸 전 단어의 d2 conditional을
`p2(y)`라 하자. 각 conditional은 RFL과 같은 exact count+unigram smoothing이다.

```text
p_i(y) = [c_i(y) + lambda*p0(y)] / [N_i + lambda]
```

unigram 대비 각 관계행이 추가한 log evidence를 합한다.

```text
q(y | w[t-2],w[t-1])
  proportional to
  p0(y) * [p1(y)/p0(y)]^a * [p2(y)/p0(y)]^b
```

`a,b>=0`는 train-only calibration slice에서 정하는 scalar 두 개다. row가 없으면 `p_i=p0`라 해당 관계는
정확히 항등원이 된다.

이 식은 d1과 d2 분포의 단순 평균이 아니다. 두 관계가 같은 target을 지지하면 곱으로 강화되고,
서로 다른 target을 지지하면 정규화 경쟁을 한다. exact joint interaction을 저장하진 않지만 현재 두 주소의
관계증거를 한 Read에서 결합한다.

### calibration의 형식

```text
f1(y)=log[p1(y)/p0(y)]
f2(y)=log[p2(y)/p0(y)]
q_ab(y)=p0(y)exp(a*f1(y)+b*f2(y))/Z(a,b)
```

calibration log likelihood는 `a,b`에 대한 log-linear exponential-family likelihood다. Hessian은 feature
covariance의 음수이므로 concave하고, `a,b>=0`에서 국소 노브 사냥 없이 단일 전역 optimum을 구할 수 있다.
optimum이 경계 `b=0`이면 d2는 자동 항등원이 되며 이를 실패 수리용 새 weight 탐색으로 반복하지 않는다.

word-event oracle에서는 word likelihood로 싸게 반증하지만, 최종 `a,b`는 adapter 완성 뒤 OOV 철자와
separator를 포함한 full raw-character calibration likelihood로 다시 고정한다. 두 값을 같은 성능증거로
섞지 않는다.

## 3. 전 어휘를 펼치지 않는 exact sparse normalization

row `i`에서 count가 없는 target은

```text
r_i(y) = p_i(y)/p0(y) = lambda/(N_i+lambda) = k_i
```

로 모두 같은 비율을 가진다. 두 row의 explicit target 합집합을 `S`라 하면

```text
Z = [1-sum(y in S)p0(y)] * k1^a*k2^b
    + sum(y in S) p0(y)*r1(y)^a*r2(y)^b
```

이다. 따라서 normalization은 `O(deg(row1)+deg(row2))`이고 vocabulary 크기만큼 softmax하지 않는다.

1M 실제 row의 degree는 d1 p50/p95/p99 `1/8/31`, d2 `1/9/34`였다. 따라서 첫 구현은 두 row를 word
onset에서 한 번 scratch union으로 합치고 word가 끝날 때까지 재사용한다. 최대 degree는 크므로 max만 보고
고정 array를 잡지 않고 실제 scratch peak를 기록한다.

## 4. GLIM prefix interval의 exact mass

canonical GLIM rank에서 prefix `u`의 interval을 `I(u)`라 하자. unigram trie가 주는 prefix mass를
`U(u)`라 하면 q의 비정규화 prefix mass는

```text
Q(u) = [U(u)-sum(y in S intersect I(u))p0(y)] * k1^a*k2^b
       + sum(y in S intersect I(u)) p0(y)*r1(y)^a*r2(y)^b
```

이다. 합집합 `S`를 canonical rank로 정렬하면 interval 양끝의 binary search와 sparse prefix sum으로
`Q(u0)`, `Q(u1)`, terminal mass를 exact하게 읽을 수 있다.

이로써 corpus relation evidence가 GLIM bit-prefix의 다음 선택확률로 직접 변환된다. embedding, hidden vector,
전체 vocabulary softmax가 없다.

## 5. 여섯 메커니즘

### State

- canonical GLIM word-program trie와 unigram prefix mass.
- d1·d2 exact sparse count rows.
- 최근 두 complete word program 또는 OOV sentinel.
- scalar `a,b`.
- GLIM4-01 character fallback state.

### Write

`w[t-1]->w[t]`, `w[t-2]->w[t]`의 complete word-program address와 successor count를 각각 쓴다.

### Compose

RFL의 정수 row merge와 segment 경계 마지막 두 word/처음 두 word 재생으로 exact하다.

### Read

d1·d2의 unigram 대비 sparse likelihood ratio를 곱하고 canonical GLIM prefix interval로 다음 bit mass를 읽는다.

### Credit

count는 관측 정수 증가만 한다. `a,b`는 calibration log likelihood의 전역 scalar다. target별 학습 vector는 없다.

### LegalOutput

RPC raw-character mode 계약에 따라 word-prefix mass와 GLIM4-01 ESC branch를 합쳐 모든 legal character와
separator를 정확 정규화한다.

## 6. joint exact 장부와의 관계

1M 구조 감사:

```text
train word events                 241,944
joint context events              200,480
unique joint context rows         173,632
unique joint edges                192,833
mean degree                         1.111
count=1 row fraction               92.21%
degree=1 row fraction              94.29%
validation context seen             9.17% of all word events
validation target in seen row        1.07% of all word events
```

joint exact row는 interaction을 직접 보존하지만 1M에서는 거의 episodic singleton 장부다. sparse log-odds는
새 joint row를 만들지 않고 이미 coverage가 높은 d1·d2 통계를 factorized conjunction으로 읽는다.

## 7. 과거 실패와 문헌 환원

- generic log-linear interpolation과 sparse backoff exact normalization의 알려진 특수형이다.
- GLIM Hamming·글자모양을 의미로 쓰지 않는다.
- d1·d2 address-value count를 평균상태에 넣지 않고 sparse row로 분리 보존한다.
- exact joint interaction은 표현하지 못하므로 XOR형 문맥관계에는 실패한다.
- vocabulary 전체를 펼치는 softmax가 아니라 background constant+explicit union으로 exact normalization한다.
- GLIM 고유분은 generic log-odds가 아니라 canonical word-program prefix interval Read와 legal bit output이다.

가장 가까운 과거 실패는 separate relation score를 단순 더한 CCTC와 exact suffix ledger다. 이번 차이는
다음값 자체의 conditional count ratio만 쓰고, target 전체 질량을 exact 정규화하며, sparse background를
버리지 않는다는 점이다.

## 8. 가장 싼 반증

adapter toy 뒤 같은 1M train/calibration/validation에서 word-event oracle만 측정한다.

```text
A: unigram
B: arithmetic d1+unigram
C: sparse log-odds d1 only
D: sparse log-odds d1+d2
E: exact joint2 backoff (상한·비용 참고, baseline 아님)
```

검사:

1. sparse Z와 dense vocabulary enumeration 최대오차 `<=1e-12`.
2. 모든 q가 finite, 합 `1±1e-12`.
3. row miss에서 q가 unigram과 exact 일치.
4. `D-C`가 d2의 고유 Read 이득.
5. validation target을 보지 않은 `a,b`.
6. key/index/payload/scratch와 word-event latency 분리 회계.

단발 결과는 다음처럼 기록한다.

- D가 C보다 나쁘면 d2 log-odds Read만 `LOCAL_FAIL`; d1과 adapter는 유지.
- C가 B보다 나쁘면 product 결합만 `LOCAL_FAIL`; arithmetic d1 baseline 유지.
- joint E가 좋아도 총장부 성장률과 coverage를 별도 판정.

## 9. 고유 예측

```text
d2 scalar average의 +0.00095보다,
unigram 대비 d1·d2 evidence를 곱한 D-C가 더 크면서
joint exact row 173,632개의 추가 저장 없이 exact normalization된다.
```

이 예측이 틀리면 sparse log-odds Read를 닫는다.

## 10. 현재 판정

```text
판정: KNOWN_CORE__READY_FOR_APPROVAL_AFTER_ADAPTER_TOY
코드·CPU·GPU 실행: 0회
우선순위: raw-character adapter toy가 먼저
```
