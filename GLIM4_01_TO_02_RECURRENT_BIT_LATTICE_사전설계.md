# GLIM4-01 -> 02 Recurrent Bit Lattice 사전설계

## 새 몸통

64개 GLIM frame bit 위치가 각각 C차원 장기상태를 가진다. 시간 t의 각 node는 다음만 본다.

- 자기 canonical bit와 이전 frame 대비 XOR bit.
- 이전 시간의 자기/좌/우 GLIM bit-node 상태.
- shared gate/candidate law.

`s_t = gate*s_(t-1) + (1-gate)*candidate`

token embedding, learned token output head, attention, flattened token vector가 없다. 상태의 64축은
전 layer·전 시간에 GLIM bit 위치로 고정된다. 출력은 exact sequential 초→중→종 grammar다.

## 100K gate

- TRUE/TOKEN 동일 init/schedule/73k 안팎 params, 100K/800 step.
- closed-vocab BPC를 exact 계산.
- 이전 sequential field TRUE 7.08939보다 +0.50 이상 개선.
- exact bigram 6.01546과 격차 <=0.75.
- TOKEN-TRUE >=0.15, finite, strict checkpoint, 합법 open-vocab 생성.

통과하면 연산과 temporal body가 전면 교체된 것으로 GLIM4-02를 정식 연다. 실패하면
recurrent lattice 폭·gate 인접조정 없이 폐기한다.
