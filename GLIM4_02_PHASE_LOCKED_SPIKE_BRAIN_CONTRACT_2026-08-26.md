# GLIM4-02 Phase-Locked Spike Brain 봉인 계약

날짜: 2026-08-26  
상태: 이론 계약. 자연어 학습 승인 전.

## 1. 판정할 단 하나의 가설

GLIM 실행문법의 `선택 상태 q`와 관측 비트 `b`를 고정 배선의 스파이크 사건으로 흘리면, 문자 벡터나 RWKV/GRU/Attention 없이도 지속 스파이크 상태가 64선택비트 밖의 초·중성 관계를 보존하고 처음 보는 조합의 다음 선택비트를 예측할 수 있다.

이 실험은 SNN 일반론을 검증하지 않는다. `GLIM의 초·중·종 실행 순서와 부분구조가 실제 기억·조합 일반화의 주인인가`만 검증한다.

## 2. 이전 실험과의 비중복 경계

- `glim_spiking_lm_v30p5_colab.py`: LIF는 문자 내부 인코더이고 실제 문맥 연산은 RWKV가 했다. 재사용 금지.
- `GLIM2_01_COLAB.py`: LIF 트랙은 no-LIF보다 검증 PPL이 나빴고 상태 폭주·표현 붕괴가 관찰됐다. 단순 LIF 삽입 금지.
- `GLIM4_01_CEPS_ONE_EXPERIMENT_LOCAL.py`: 선택비트를 임베딩한 뒤 GRU가 문맥을 계산했다. GRU와 학습 문자 임베딩 금지.
- `GLIM3_155_FINITE_ELIGIBILITY_TRACE_BINDER.py`: 과제별 카운트 장부다. 장부·키 조회 금지.
- `GLIM3_420P_SYNTHETIC_STATE_CREDIT.py`: 동결 벡터 상태의 사후 어댑터다. 외부 몸통·교사 상태 금지.
- SpikeGPT류 `토큰 임베딩 + Spiking RWKV/FFN`도 본 가설과 다르다.

## 3. 봉인된 계산 구조

### 입력

`GLIM4_01_CEPS_ONE_EXPERIMENT_LOCAL.compile_program()`의 정확한 실행문법을 쓴다.

- 합법 코드워드: 11,185
- 최소 문법 상태: 240
- 실제 선택 상태: 59
- 강제 비트는 배선으로 통과시키고, 확률 선택이 필요한 `(q, b)`만 시간 사건으로 보낸다.
- `q`는 학습된 문자 ID가 아니라 컴파일러 프로그램 카운터다.
- 문자 경계는 상태 초기화가 아니라 별도 경계 스파이크다.

### 사고기관

하나의 지속 ALIF 계열 순환 스파이크 몸통만 쓴다.

1. 현재 `q`로 다음 비트의 logit을 먼저 읽는다.
2. 그 뒤에야 실제 `b`를 0/1 이중선 스파이크로 입력한다.
3. 막전위, 적응 임계치, 여과 스파이크 상태는 문자 경계를 넘어 유지한다.
4. 서로 다른 고정 감쇠시간을 둬 짧은 획 흐름과 긴 문맥을 한 상태에서 보존한다.
5. 출력은 현재 `q`가 여는 고정 경로에서 스파이크 상태만 읽는다.

금지: 문자 ID 임베딩, 문자 벡터 테이블, GRU/LSTM/RWKV/Transformer, Attention, 과거 문장 장부, n-gram 키 조회, 외부 pretrained weight/teacher.

### 누출 불변량

현재 비트가 0이든 1이든 그 비트를 관측하기 전 logit은 완전히 같아야 한다. 관측 뒤의 다음 상태는 달라야 한다.

## 4. 이번 한 번의 실험

자연어부터 돌리지 않는다. 먼저 `초성 A + 지연 + 중성 B -> 처음 보는 A/B 조합 음절` 합성 시험만 한다.

- TRUE: 정식 GLIM 코드
- SHUFFLE: 선택길이와 코드워드 다중집합은 같고, 음절-코드 대응만 섞은 코드
- RESET: 학습된 TRUE 몸통을 목표 직전에 초기화하는 인과 절제
- 학습 조합과 평가 조합을 분리하되 모든 초성과 중성은 학습에 각각 등장한다.
- 지연은 64 선택사건보다 길어야 한다.
- 평가는 목표 음절의 선택비트만 한다.
- 세 팔의 초기 가중치·배치 순서·학습량은 일치시킨다.

이번 합성 시험에서는 surrogate-gradient BPTT를 `몸통 용량 상한 검사`로만 허용한다. 통과해도 이것을 GLIM 전용 학습법의 완성으로 부르지 않는다. 다음 단계에서만 선택상태에 잠긴 sparse eligibility credit를 별도 검증한다.

## 5. 선행 정확성 문턱

하나라도 실패하면 학습 금지.

- 문법 11,185/240/59, prefix-free, 정규화 오차 기준 통과
- TRUE/SHUFFLE 코드 길이 완전 일치, 전단사, 고정점 1% 이하
- query-before-observe 현재 logit 오차 0
- 단독/배치 step 일치 오차 1e-6 이하
- 모든 상태·logit finite
- 초기 TRUE/SHUFFLE state_dict 완전 동일

## 6. 합성 승격 문턱

전부 만족해야 다음 자연어 한 번을 설계한다.

- TRUE held-out target BPC가 SHUFFLE보다 0.10 이상 낮음
- TRUE held-out target BPC가 RESET보다 0.10 이상 낮음
- TRUE held-out 선택비트 정확도 75% 이상
- 발화율 0.5% 이상 50% 이하
- 평가 지연 선택사건 중앙값 64 초과
- 현재 비트 누출 0, NaN/Inf 0

실패하면 하이퍼파라미터 순회 금지. `GLIM4_DYNAMIC_BRAIN_NO_GO_2026-08-26.md`와 GLIM2/3/4 전체 실패사를 다시 감사한 뒤 가설 자체를 판정한다.

## 7. 주장 경계

- 통과가 뜻하는 것: GLIM 부분구조에 잠긴 지속 스파이크 몸통이 장거리 조합 일반화 능력을 가질 가능성.
- 통과가 뜻하지 않는 것: 자연어 성능, Transformer 승리, 속도·전력 우위, 학습법 완성, 신규성 확정.
- SNN은 그릇일 뿐이다. TRUE가 SHUFFLE를 못 이기면 GLIM 전용 사고기관이 아니라 일반 순환망 재탕으로 판정한다.

## 8. 근거

- 로컬: `GLIM2_01_COLAB.py`, `glim_spiking_lm_v30p5_colab.py`, `GLIM4_01_CEPS_ONE_EXPERIMENT_LOCAL.py`, `GLIM3_155_FINITE_ELIGIBILITY_TRACE_BINDER.py`, `GLIM3_420P_SYNTHETIC_STATE_CREDIT.py`
- e-prop: https://www.nature.com/articles/s41467-020-17236-y
- SpikeGPT: https://arxiv.org/abs/2302.13939
- BrainTrace: https://www.nature.com/articles/s41467-026-68453-w
