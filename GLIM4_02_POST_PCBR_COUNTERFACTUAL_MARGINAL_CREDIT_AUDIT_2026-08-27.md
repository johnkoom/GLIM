# GLIM4-02 PCBR 이후 counterfactual marginal credit 가설 감사

작성일: 2026-08-27  
판정: `REJECT_BEFORE_EXPERIMENT__UNSTABLE_SELF_TARGET_AND_DUPLICATE_CREDIT_FAMILY`

## 검토한 가설

분리 register의 각 cell을 하나씩 읽었을 때의 다음 GLIM 공동손실을 재서

```text
A_tj = loss(no_memory) - loss(read_cell_j)
```

를 만들고, `A_tj`가 큰 cell을 고른 현재 query와 그 cell을 과거에 쓴 postfix에 동시에
신용을 주는 방식을 검토했다. write eligibility는 cell에 붙여 보존하고, 양의 누적 신용이
없는 cell은 덮어써 상태포화를 막는다는 후보였다.

겉보기에는 PCBR의 query 부재, hard-address 붕괴, 장거리 BPTT를 한꺼번에 고친다. 그러나
전체 계보와 자연 PCBR 결과를 대조하면 지금 합성실험을 열 근거가 없다.

## 기각 이유

### 1. 자연어에서 신용표적이 먼저 존재하지 않는다

`A_tj`가 안정적으로 생기려면 decoder가 이미 cell content를 유용한 예측으로 바꿀 수 있어야
한다. 반대로 decoder가 그 기능을 배우려면 router가 먼저 유용한 cell을 공급해야 한다.

```text
memory unused -> every A_tj near zero -> router gets no credit
router untrained -> useful memory rarely read -> decoder gets no memory gradient
```

이 0 고정점은 학습률이나 address 수 문제가 아니다. 합성 copy 과제에서는 target과 같은
content를 찾아 표적을 인공적으로 만들 수 있지만, 자연어에서는 다음 글자가 과거 content의
복사본이 아니므로 같은 지름길이 없다.

### 2. 실제 자연 teacher 상한이 열리지 않았다

`GLIM4_02_PCBR_NATURAL_WORDSTART_GATE_RESULT_2026-08-27.json`에서 네 cell을 전부 펼쳐 준
PCBR조차 LOCAL보다 전체문자 `0.000105 BPC` 나빴다. ZERO MEMORY 악화도 `0.006895 BPC`뿐이다.
즉 현재 value/decoder에서 counterfactual router가 증류할 큰 자연 memory gain이 관측되지
않았다. teacher가 이기지 못했는데 student router부터 만드는 것은 순서가 거꾸로다.

### 3. counterfactual 경로선택 계보와 같은 불안정성이 이미 관측됐다

- `GLIM3_470P`: 실제 다음글자 손실로 만든 자기표적의 재방문 일치가 `54.01%`, 선택
  균형정확도가 `53.98%`라서 종료됐다.
- `GLIM3_474P`: 이전 경로승패가 현재 경로승패를 예측한 균형정확도는 `50.29%`였고,
  표준경로보다 CE가 나빠 종료됐다.
- `GLIM3_212A`: cell utility와 delayed sparse transition을 직접 기록했지만 profile에서
  full accuracy `0.0625`, strongest control `0.25`였고 정식 자연 판정도 열리지 않았다.

이번 후보는 cell별 marginal을 쓴다는 차이는 있으나, **현재 모델의 순간 손실우열을 다음
router의 자기교사로 쓴다**는 학습 인수분해가 같다. 안정적인 자연 표적이 새로 추가되지
않았다.

### 4. 합성 PASS가 자연 병목을 검증하지 못한다

copy/role 합성에서는 target을 보고 어떤 과거 content가 정답인지 정확히 역산할 수 있다.
그 순간 write/read 신용은 이미 정답 role label과 동형이다. 이 판을 통과해도 자연어에서
latent query가 태어났다는 증거가 아니라, 정답으로 주소교사를 만든 self-test일 뿐이다.

### 5. 상태 종류도 새롭지 않다

runtime 상태는 여전히 `address -> value` register이고, 학습은 counterfactual expert
selection/three-factor eligibility다. 추상 범주가 기존이라는 이유만으로 죽이지는 않지만,
이번에는 실제 update/read/credit 식도 212A·470·474와 충분히 겹친다. 새 이름으로 합성판을
여는 것은 번호판 교체다.

## 이번 감사로 확정한 새 조건

다음 가설은 router를 먼저 만들지 않는다. 아래를 코드 전에 만족해야 한다.

1. 현재 모델의 경로우열과 무관한 **안정된 미래 관측량**을 각 기억모듈의 직접 학습표적으로
   정의한다.
2. 같은 표적이 write와 read를 구성적으로 묶어 별도 주소교사가 필요 없어야 한다.
3. raw GLIM 부분구조가 그 표적을 TOKEN/SHUFFLE보다 작게 예측한다는 train-only 자연
   정보 하한이 있어야 한다.
4. 여러 모듈 출력은 독립 초중종 확률이 아니라 하나의 합법 GLIM 공동분포에서 경쟁해야 한다.
5. 합성 과제는 target에서 source 주소를 역산할 수 없는 latent-layout이어야 한다.

`future profile`, `predictive state`, `multi-horizon memory`라는 이름만 쓰면 214/219/350Q/618,
Memory Mosaics 계열의 재표기다. 다음 작업은 GLIM phase가 안정된 미래 관측량을 어떻게
비중복적으로 분해하는지 이론식 하나를 찾는 것이며, 그 전 GPU 실행은 금지한다.

## 근거

- `GLIM4_02_PCBR_NATURAL_WORDSTART_POST_AUDIT_2026-08-27.md`
- `GLIM4_02_PCBR_NATURAL_WORDSTART_GATE_RESULT_2026-08-27.json`
- `GLIM3_470P_Q3_RELATION_COUNTERFACTUAL_HARD_ARBITRATION_GATE.py`
- `GLIM3_474P_Q3_RELATION_CAUSAL_REGRET_LEDGER_GATE.py`
- `GLIM3_212A_TARGETED_SPARSE_TRANSITION_LEARNING.py`
- `GLIM4_01_PREDICTIVE_LOGIC_STATE_LINEAGE_AUDIT_2026-08-26.md`
- `GLIM4_01_POST_DHBA_NONMONOTONE_STATE_TRILEMMA_2026-08-26.md`

