# GLIM4-02 세 후보 연속 환원 뒤 기본가설 재감사 3

작성일: 2026-08-27  
판정: `REVISE_TO_GENERAL_ENGINE_PLUS_GLIM_EXECUTION__NO_NEXT_EXPERIMENT_YET`

## 연속 차단

1. 불확실성-운반 관계필터: Kronecker 전이 Kalman/RLS/Bayesian Layer로 환원.
2. 지연 인과기억 승격: future-gradient selective cache/eviction/eligibility로 환원.
3. 가역 이진장: 고정 binary convolutional RNN 또는 길이와 함께 크는 circuit로 환원.

세 후보는 각각 불확실성, 중요도, bit-native 물리를 추가했지만 관계기억 삼중 딜레마를
깨지 못했다.

## 틀린 기본 묶음

```text
GLIM 표현이 의미관계의 정보량도 줄이고,
새 고정상태가 Transformer의 가변 recall도 그대로 가지며,
현재 GPU에서도 즉시 더 빨라야 한다.
```

이 세 요구는 동시에 보장될 수 없다. 복호 가능한 표현은 semantic information을 늘리지
않고, 독립 관계의 exact recall은 관계 수에 비례한 상태가 필요하며, bit-sparse 연산은
현재 dense GPU에서 자동으로 빠르지 않다.

## 유지할 기본가설

```text
의미 predictive engine은 일반 문제로 발명·검증한다.
GLIM은 raw executable stream, exact legal output, OOV input composition을 담당한다.
엔진 성능과 GLIM 소유효율은 따로 측정한 뒤 end-to-end에서 합친다.
```

일반 엔진이 generic이면 generic이라고 판정한다. 그것을 GLIM 의미소유로 포장하지 않는다.

## 다음 실험을 못 여는 이유

현재 남은 후보들은 모두 아래 중 하나다.

- known strong body를 GLIM에 붙이는 benchmark: 성능공학이지 새 알고리즘이 아님.
- selective external memory: cache/attention 계열.
- fixed recurrent compression: RWKV/xLSTM/SSM 계열.
- 프로그램/장부: 자연 구조가정 또는 O(T) memory.
- bit hardware: 실제 측정장치가 없음.

따라서 지금 GPU를 계속 돌리면 사용자가 금지한 `실험을 위한 실험`이 된다.

## 재개 관문

다음 한 판은 후보가 다음 중 하나를 새로 제공할 때만 연다.

1. 자연 한국어 관계분포에 대한 검증 가능한 압축가정과 train-only 적용량.
2. 기존 세 메모리 계열과 다른 state/update/read 식.
3. 실제 bit-event 하드웨어 비용 측정환경.

목표는 미달성이다. 이번 중지는 포기가 아니라, 같은 실패를 숫자만 바꿔 반복하지 않는
사전 차단이다.

