# GLIM3 701 — TAPES 사전설계

`TAPES = Tri-Axial Primitive Execution State`.

700의 고정 binary-program hash를 폐기한다. 히든 lane은 계속 `4x4x4` tensor지만,
초·중·종 각 mode가 GLIM의 실제 제자 원시명령
`X/Y/O/UP/DOWN/LEFT/RIGHT`를 순서대로 실행한다.

```text
A(c) = A(atom_m) ... A(atom_1)
B(j) = B(atom_m) ... B(atom_1)
C(t) = C(atom_m) ... C(atom_1)
S_t = S_(t-1) ×1 A(c_t) ×2 B(j_t) ×3 C(t_t) + write(h_t)
```

각 원시작용자는 lane별 학습 가능한 `4x4` skew parameter의 Cayley transform이다.
토큰별·자모별 학습 table은 없고 `3 roles x 7 atoms`만 학습한다. 역할 gate를 0에서
시작해 GI/TRUE/TOKEN/SHUFFLE의 step0 logits를 exact 동일하게 만든다.

## 692·700과 다른 점

- 692: 세 역할을 같은 4D 상태에 직렬 실행했다. TAPES는 독립 tensor mode에 실행해
  joint 상태용량을 `4³`으로 곱한다.
- 700: tensor mode는 맞지만 연산자가 고정 의사난수였고 scalar gate만 학습했다.
  TAPES는 원시명령 자체가 loss로부터 학습된다.
- 입력 우회 제거: 모든 KPS 팔은 같은 scratch token embedding을 쓴다. canonical
  GLIM58 입력을 공통으로 깔아 프로그램 대조를 흐리지 않는다.

## 봉인 대조와 문턱

- TF: 같은 token embedding/parameter/학습토큰의 causal Transformer
- GI: 모든 원시 프로그램 identity
- TRUE: 실제 GLIM 원시명령
- TOKEN: 같은 프로그램 triple multiset의 전역 derangement
- SHUFFLE: 빈도대 보존 derangement

1시드 1,000-step에서 parameter `±0.5%`, finite, causal, step0 exact,
`TF-TRUE >=0.15`, `GI-TRUE >=0.15`,
`min(TOKEN,SHUFFLE)-TRUE >=0.10`, wall time `<=1.25x`를 모두 요구한다.
하나라도 실패하면 primitive 수·gate·decay·mode·FFN을 조정하지 않고 닫는다.
모두 통과할 때만 3시드와 4배 데이터로 간다.

