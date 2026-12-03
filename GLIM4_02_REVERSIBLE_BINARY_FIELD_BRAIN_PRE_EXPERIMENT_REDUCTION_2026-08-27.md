# GLIM4-02 가역 이진장 사고기관 사전 환원 감사

작성일: 2026-08-27  
판정: `REJECT_BEFORE_CODE__BINARY_CONVOLUTIONAL_RNN_OR_GROWING_CIRCUIT`

## 후보

GLIM bit event를 2차원 이진 격자에 주입하고 XOR/AND/회전 같은 국소 가역규칙으로 파동을
전파한다. 주소와 값은 서로 다른 channel pattern으로 결합하고, 현재 query pattern과의
공명/popcount로 읽는다. bit-native이고 병렬 하드웨어에 맞는다는 장점이 있다.

## 여섯 식 감사

```text
State:   fixed B-bit lattice X_t
Write:   X_t <- ReversibleLocalRule(X_(t-1), address_t, value_t)
Compose: segment circuit U_B o U_A
Read:    popcount(Query(q_t) AND X_t) or learned local decoder
Credit:  reverse circuit/BPTT or local eligibility
Legal:   exact GLIM prefix-chain joint output
```

## 근본 분기

1. 구간 circuit를 버리고 현재 lattice `X_t`만 남기면 유한상태 binary convolutional RNN이다.
   상태는 `2^B`개뿐이므로 임의 관계가 늘면 반드시 충돌한다.
2. exact 역추적·관계복원을 위해 구간 circuit를 보존하면 circuit 길이가 원문과 함께
   `O(T)`로 커져 attention/table과 같은 가변메모리가 된다.
3. query 공명을 holographic pattern으로 만들면 VSA/HDC/reservoir 계열이며 binding
   collision과 semantic key 학습 문제가 그대로 남는다.

가역성은 이미 넣은 정보를 소실 없이 옮길 수 있게 하지만, 제한된 격자에 새 독립정보를
계속 넣을 용량을 만들지는 않는다. 어떤 사건을 지울지 고르면 다시 cache eviction 문제다.

## GLIM과 하드웨어

GLIM bit를 변환 없이 주입하는 것은 명확한 실행 장점이다. 그러나 GPU tensor로 모사하면
국소 sparse update가 dense kernel보다 느릴 가능성이 크고, 실제 FPGA/ASIC/neuromorphic
측정환경이 없으면 전력·속도 우위를 검증할 수 없다. semantic relation의 수 역시 줄지 않는다.

## 결정

현재 GPU 합성시험을 열지 않는다. 실제 bit-event hardware가 생기면 실행효율 후보로 다시
열 수 있지만, 지금은 새 predictive-state 정보원이나 관계선택 원리가 아니다.

