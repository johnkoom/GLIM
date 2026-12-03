# GLIM4-01 Shared Operator Flow 사전설계

## 장부에서 바꾸는 근본

order64는 `과거 64비트 -> 다음 횟수`를 문맥마다 저장한다. 새 후보는 과거 문맥을
저장하지 않는다. GLIM 실행 비트 하나가 들어올 때마다 **모든 문맥이 공유하는 작은
상태전이 연산자**를 실행하고, 다음 비트는 그 누적 상태에서 유추한다.

가변 GLIM code는 이미 실행 중인 비트가 flag/초성 길이/초성 payload/중성/종성 중
어느 위치인지 63개 deterministic phase로 알려 준다. 사건 `(phase, bit)`는 embedding을
조회하는 값이 아니라 상태에 곱해지는 연산자를 선택한다.

## 단일 가설

상태 `h`와 rank `r`에 대해 각 사건은 다음 저랭크 연산을 공유한다.

`h' = RMSNorm(h + tanh(U ((V h) * a[phase, bit]) + e[phase, bit]))`

- `U,V`는 모든 126개 사건이 공유한다.
- `a`만 phase와 0/1에 따라 저랭크 연산을 고른다.
- 서로 다른 bit-path는 비가환 연산자의 서로 다른 곱이 되므로 bit 순서가 보존된다.
- 같은 초·중·종 부분경로는 같은 연산자 부분곱을 재사용한다.
- 다음 phase의 readout도 모든 문맥이 공유한다.

따라서 corpus가 100K에서 100M으로 늘어도 parameter와 실행 state 크기는 고정이다.
문맥 key, successor row, token embedding, attention/KV cache는 없다. 지식은 저장된 문장
목록이 아니라 반복 학습된 `U,V,a,e,readout`에만 남는다.

## 기존 recurrent lattice와 다른 점

기존 lattice는 한 글자를 64개 위치 vector로 한꺼번에 넣고 매 글자 모든 node를 덮은 뒤
평균냈다. 이번에는 가변 code의 raw bit를 실제 순서대로 하나씩 실행하며, bit가 입력값으로
사라지는 대신 **상태를 바꾸는 operator**로 끝까지 남는다. 별도 frame vector를 만들지 않는다.

## 한 알고리즘의 단계형 기각문

숫자 변경 없이 아래 순서로 한 번만 판정한다.

- state 128, shared rank 32, semantic phase 63.
- 합성: sequence 96, batch 256, 1,200 step, AdamW `1e-3`.
- 자연어: truncated stream 256bit, 64개 연속 stream, 8 epoch, AdamW `1e-3`.
- 상태는 stream 사이에서 이어지고 chunk 경계에서 gradient만 끊는다.

1. 공용 operator가 독립 난수열 `COPY32`, `XOR7_31`, `PREFIX_PARITY`를 각각 정확도
   `>=0.98`로 학습해야 한다. 실패하면 자연어 학습 금지.
2. 통과하면 TRUE/TOKEN 동일 parameter·schedule로 raw GLIM bitflow 100K를 학습한다.
   문맥별 table 0, parameter `<1M`, checkpoint `<16MiB`, finite를 확인한다.
3. TRUE가 TOKEN보다 `>=0.15 BPC` 좋고 100K order64 raw floor와 격차가 `<=0.50 BPC`면
   같은 모델을 400K로 한 번 확장한다.
4. 100K→400K TRUE 개선 `>=0.70 BPC`, parameter 증가 0, TOKEN 소유권 유지일 때만
   1M 이후를 허용한다.

실패하면 hidden/rank/step/learning-rate 인접조정을 하지 않고 Shared Operator Flow 축을
폐기한다. 통과 전에는 order64 장부와 혼합하지 않는다.
