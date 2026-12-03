# GLIM4-01 Canonical Event Latch Circuit 사전설계

작성일: 2026-08-26  
상태: `PREREGISTERED_ONE_EXPERIMENT_ONLY`

## 단일 가설

최근 비트를 계속 미는 tape 대신, canonical GLIM 구조비트의 **변화 사건**이 일어날 때만
다른 역할비트 하나를 exact latch에 쓴다. 학습은 어떤 `(변화 역할 j, 보존 역할 k)`가
미래 합법비트를 예측하는지만 고른다. latch의 보존·쓰기 물리는 학습하지 않는다.

고정 58-bit GLIM frame을 `z_t`라 하고, 후보 `(j,k), j!=k`에 대해

```text
g_j(t) = hangul(t-1,t) AND (z_t[j] XOR z_(t-1)[j])
tau_j(t) = max {s<t : g_j(s)=1}
m_jk(t) = z_tau_j(t)[k]
```

로 둔다. `tau`를 저장하거나 출력하지 않는다. 실제 상태는 선택된 latch의 value, valid,
포화 age뿐이다. 읽기는 `age>=9글자`일 때만 허용해 기존 8글자 창과 겹치지 않는다.

## 정확 불변량

MUX 갱신은 다음뿐이다.

```text
if g_j(t): value_jk <- z_t[k]; valid_jk <- 1; age_jk <- 0
else:      value_jk <- value_jk; age_jk <- min(age_jk+1, 64)
```

귀납적으로 `value_jk`는 마지막 `g_j=1` 사건의 역할 `k` 비트와 항상 같다. 사건이 다시
일어나지 않으면 거리와 무관하게 영구 보존된다. 각 latch의 `(j,k)`는 고정 metadata라
초·중·종 및 frame 위치가 서로 섞이지 않는다. 상태량은 corpus 크기와 무관하다.

## 기존 실패와의 차집합

- Predictive Error Clock: 예측오류가 아니라 canonical GLIM 변화가 시계를 연다.
- Parallel Role Tapes: 모든 사건을 shift하지 않고 선택된 사건값 하나를 exact HOLD한다.
- resonance/cache/pointer: 과거 위치, ring, key, successor row를 저장·조회하지 않는다.
- arbitrary Boolean state: 상태비트마다 `마지막 canonical 사건값`이라는 검증 가능한 뜻이 있다.
- 25/153 event write: 모델 부호변화나 SRL 정답행동이 아니라 OOF next-bit residual로
  `(j,k)`를 선택한다.
- Boolean MUX gate: STE로 write gate를 학습하지 않는다. MUX와 사건식은 고정 정수회로다.

광의의 gated memory와 Boolean clause learning은 기존 연구와 겹친다. 새 주장 범위는
GLIM 변화사건, exact semantic latch, 합법 grammar residual, matched code controls의 결합뿐이다.

## 회로복잡도 분리

canonical frame에서 `j`번 역할 변화는 XOR 하나와 고정 위치선으로 계산된다. 초·중·종
역할도 고정 배선이다. 반면 11,172개 음절을 임의 재배정한 control에서 같은 자연 역할
분할을 작은 회로가 보존한다는 보장은 없다. 회로 개수 counting에 따르면 임의 label의
대부분은 작은 Boolean 회로로 표현되지 않는다. 이 판은 그 확률적 분리를 선언으로 믿지
않고 TRUE/빈도대 SHUFFLE/TOKEN에서 같은 후보·latch·tree 예산으로 직접 반증한다.

## 학습 계약

1. GLIM4-01 C5X의 `raw256`, JOINT/NEAR base, OOF WORD/FAR residual을 그대로 재현한다.
2. 후보는 58x58에서 `j=k`를 뺀 3,306개뿐이다.
3. train OOF base gradient를 grammar-node 안에서 중심화한다.
4. `age>=9`인 valid/0/1 세 집단의 Newton gain에서 MDL 고정비를 뺀 순서로 고른다.
5. trigger당 최대 4개, value당 최대 4개, 총 64 latch만 허용한다.
6. latch residual tree는 grammar node별 최대 깊이 6, 기존 Newton 정수특징 learner를 쓴다.
7. calibration은 WORD/FAR만 쓴 부모와 WORD/FAR/LATCH를 따로 고른다. LATCH weight 0을
   포함하므로 후보는 부모를 억지로 악화시키지 않는다.
8. 출력은 기존 prefix-free legal GLIM grammar의 choice bit를 거쳐 joint character
   probability로 환산한다.

학습 embedding, dense hidden, attention, pointer, keyed ledger, STE, 외부 모델은 없다.

## 단 한 번의 자연어 판

- corpus: `glim_61_corpus_cache_50m.npz`
- train: train prefix 100K chars
- calibration: 다음 25K chars
- test: 봉인 val prefix 25K chars
- sample: train 120K / calibration 40K / test 60K legal choice bits
- local state: raw256, complete previous characters 8개
- latch state: 64 x `(value 1 + valid 1 + saturating age 7)` = 576 bits
- arms: TRUE, frequency-binned SHUFFLE, global TOKEN
- 각 arm은 자기 train만으로 64개 `(j,k)`를 고르며 회로·상태·tree 상한은 동일하다.

## 봉인문

아래를 모두 통과해야 한다.

1. TRUE LATCH가 matched C5X 부모를 `>=0.10 character BPC` 개선.
2. TRUE latch 순이득이 SHUFFLE과 TOKEN보다 각각 `>=0.02 BPC` 큼.
3. TRUE calibration이 LATCH weight `>0` 선택.
4. grammar-node 안 latch 행 뒤섞기가 choice-bit loss를 악화하고 CI95 low `>0`.
5. TRUE selected latch 중 test `age>=64` read가 전체 choice의 `>=1%`에서 활성.
6. streaming MUX와 정의식의 value/valid/age 불일치 0.
7. TRUE/SHUFFLE/TOKEN frame-row multiset 동일, mapping moved rate 1.
8. state/parameter 상한, causality, finite, legal grammar roundtrip 통과.

하나라도 실패하면 `change-triggered last-value latch` 축을 닫는다. latch 수, gap, tree 깊이,
trigger 식을 조정한 재시험은 하지 않는다. 통과해도 GLIM4-02가 아니라 1M 독립 재판만 연다.

## 기존 자연 하한

C5X/boosted fixed-state bit law는 25K~1M에서 TRUE-SHUFFLE `0.147~0.243 BPC`,
TRUE-TOKEN `0.380~0.533 BPC`를 이미 냈다. 새 latch는 weight 0 안전경로로 이 바닥을
보존하면서 장거리 순이득 `0.10`을 추가해야 한다. 이 수치는 성공 예언이 아니라 실행을
허용하는 기존 자연자료 하한과 이번 후보의 자살선이다.

## 문헌 경계

- gated recurrent memory: <https://proceedings.mlr.press/v107/can20a.html>
- Tsetlin Boolean clauses: <https://proceedings.mlr.press/v139/abeyrathna21a.html>
- random Boolean circuit counting 경계: <https://www.theoryofcomputing.org/articles/v016a009/>
