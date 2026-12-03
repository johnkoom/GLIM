# GLIM4-P 연속탐색 Cycle 183 — 학습기·장부 결합 감사

날짜: 2026-08-30  
판정: `READY_FOR_AUTONOMOUS_1M_FALSIFICATION__GLIM4_B_SLL`

## 사용자 방향

글림비트 학습 알고리즘과 장부 알고리즘을 분리하되, 글림비트의 구조·형식·공학적 장점을
이용해 하나의 효율적인 예측기로 결합한다.

## 보존할 실제 성공원인

1. GLIM4/LCC는 exact 64-bit 문맥을 손실 없이 기억하고 합법 prefix-free 출력으로 투영했다.
2. GLIM3-678 MTT는 초성 `C`, 중성 `J|C`, 종성 `T|CJ`의 조건부 곱이 단순 additive head보다
   안정적으로 좋았다. 벡터 body가 아니라 이 출력 분해 원리만 가져온다.
3. GLIM4-01 구조장부 100K는 exact bigram보다 `+0.138893 BPC`, TOKEN보다
   `+0.027954 BPC`의 약한 TRUE 신호를 냈다.
4. GLIM55D는 BPC 자산과 역할 장부를 hidden state에 섞지 않고 최종 출력에서 독립 결합했을
   때 두 효용을 함께 보존했다.

## 반복하지 않을 실패

- GLIM55B/55C/60A의 hidden-vector additive feedback.
- GLIM3-439~452의 learned binary address / fast-weight memory.
- GLIM3-640의 pretrained Transformer body surprise residual.
- GLIM3-659~662의 partial-address successor ledger와 인접 변형.
- GLIM4-A/ELCC의 고정 64-bit count + order20 backoff 단독 확장·문턱 튜닝.

## 새 후보: GLIM4-B/SLL

`SLL = Structural Learner + Live Ledger`다.

### State

두 레일을 독립 보존한다.

- `S`: corpus 크기와 무관한 고정형 구조 count 배열.
  - next Hangul/special kind
  - `C_t | previous GLIM structural state`
  - `J_t | C_t, previous J/special state`
  - `T_t | C_t,J_t, previous T/special state`
  - `special_t | previous GLIM structural state`
- `L`: 봉인된 1M ELCC exact 64-bit 장부.
- `G`: exact-context support 구간별 두 expert의 Bayesian evidence weight 다섯 쌍.

`S`는 약 1.89MB의 고정 학습상태이고 `L`만 corpus-growing 장부다. dense vector, embedding,
attention, pretrained teacher는 없다.

### Write

훈련 문자 전이를 arm의 실제 GLIM code에서 역해석한 초·중·종/특수 구조로 바꿔 `S`의
categorical count만 한 번 갱신한다. `L`은 이미 봉인된 A/ELCC 1M 장부를 그대로 재사용한다.
validation 앞 절반에서는 `S`와 `L`의 출력확률만 관측해 support 구간별 evidence를 누적한다.

### Compose

같은 hidden state에 더하지 않는다. 문자 경계 exact-context support가 속한 구간 `b`에서

```text
P_SLL(x|h) = w_b P_L(x|h) + (1-w_b) P_S(x|h)
```

로만 결합한다. `w_b`는 수동 grid가 아니라 동일한 `1/2 : 1/2` prior에서 calibration likelihood를
누적한 두-model Bayesian weight다.

### Read

- `S`: 현재 이전 GLIM 구조 state로 고정 배열을 O(1) 조회한다.
- `L`: sorted uint64 exact key를 조회하고 기존 order20 fallback까지 포함한 합법 투영확률을 낸다.
- `G`: support 구간 하나의 scalar weight를 조회한다.

### Credit

`S`의 각 전이는 Dirichlet-KT `+1/2` count로 credit한다. `G`는 calibration의 정답 확률에만
Bayesian evidence를 누적한다. test 정답으로 상태를 갱신하지 않는다.

### LegalOutput

`S`는 19x21x28개 모든 현대 한글 조합과 13 special의 proper distribution이다. `L`도 기존
prefix-free GLIM grammar에 exact projection된다. 둘의 convex mixture는 다시 proper legal
distribution이며, 임의 bit열이나 vocab softmax로 되돌아가지 않는다. bit streaming read는 각 legal
prefix subtree 확률합으로 정의된다.

## 기존 방법과의 차이와 한계

- 일반적인 cache interpolation과 자모 factorization은 각각 선행연구가 있다. 따라서 조합의 세계 최초
  여부나 논문 novelty를 주장하지 않는다.
- 실험상 새 점은 벡터 LM 없이 fixed structural learner와 exact executable-bit ledger를 동일 legal
  GLIM distribution에서 support-evidence로 조립하는 것이다.
- 통과해도 장거리 의미·inverse relation Read나 Transformer 전체 승리를 뜻하지 않는다.

## 실행 판정

하루 안의 1M CPU 반증판이 가능하고 여섯 메커니즘이 닫혔다. 1M에서 다음을 동시에 요구한다.

- SLL이 더 좋은 단일 parent보다 `>=0.01 BPC`, paired CI95 하한 양수.
- TRUE SLL이 SHUFFLE/TOKEN SLL보다 각각 `>=0.03 BPC`, paired CI95 하한 양수.
- fixed learner state `<=2,000,000 bytes`.
- TRUE 총상태가 기존 TRUE ELCC 장부의 `1.06x` 이하.
- 모든 확률·grammar·artifact identity·mmap 무결성 통과.

하나라도 실패하면 10M을 열지 않고 SLL을 봉인한다.

## 선행근거

- Cognetta et al., EACL 2023, conditional three-hot Korean character modeling:
  https://aclanthology.org/2023.eacl-main.172/
- Lee et al., LoResMT 2025, low-resource jamo tokenization:
  https://aclanthology.org/2025.loresmt-1.8/
- O'Neill et al., 2012, Adaptive Context Tree Weighting:
  https://arxiv.org/abs/1201.2056

