# GLIM4-02 GIRH 단일 구조검증 봉인 계약

작성일: 2026-08-27  
상태: `SEALED_BEFORE_CODE_AND_GPU`

## 질문 하나

모든 canonical GLIM bit를 싼 local state가 빠짐없이 처리하고, 누적 정보량이 찬
글자 경계에서만 비싼 global state를 갱신하면, 매 bit global 갱신과 거의 같은
held-out BPC를 유지하면서 실제 처리량을 3배 이상 높일 수 있는가?

이 판은 새 의미뇌나 Transformer 우위를 주장하지 않는다. GIRH가 GLIM-native
계산절약 구조로 생존할지만 판정한다.

## 고정 데이터

- corpus cache: `glim_61_corpus_cache_50m.npz`
- frozen lower predictor: 첫 10,000,000 train characters의 order-20 raw-bit count
- neural train: 그 다음 200,000 characters
- held-out: validation 앞 100,000 characters
- canonical variable executable GLIM code와 63 phase를 그대로 사용한다.
- 외부 모델, weight, embedding, teacher는 사용하지 않는다.

## 동일 몸통

두 팔은 같은 초기값, parameter count, input, legal decoder, optimizer, batch,
TBPTT, epochs를 사용한다.

- bit/phase/legal-branch embedding
- cheap local GRU: hidden 32, 모든 bit에서 갱신
- expensive global GRU: hidden 128
- joint legal next-bit head
- AdamW, lr 1e-3, weight decay 0.01, 2 epochs, batch 64, sequence 256
- seed `40_202_827`

차이는 global clock 하나뿐이다.

- `RAW_EVERY_BIT`: 관측 bit마다 global을 갱신한다.
- `GIRH_INFO_PATCH`: frozen lower predictor의 branching-bit surprise를 누적하고,
  누적 8 bits 이상인 글자 끝에서만 global을 갱신한다. 줄바꿈, 64글자 상한,
  split 마지막도 강제 경계다.

경계는 현재까지 관측된 bit만 사용한다. 모든 bit는 local state와 next-bit loss에
남는다. 관측 삭제, residual event jump, token ID 장부는 금지한다.

## 합법 출력

실제 codeword trie에서 가능한 자식만 허용한다. 자식 하나면 확률 1, 둘이면
Bernoulli 두 확률의 합 1로 둔다. 모든 leaf codeword의 확률합 오차를 float64로
직접 감사한다.

## 봉인 문

아래를 모두 통과해야 `PASS_GIRH_COMPUTE_GATE`다.

1. `GIRH BPC <= RAW BPC + 0.05`
2. `GIRH global update / RAW global update <= 0.20`
3. 같은 GPU·같은 batch의 warm inference 처리량 `GIRH / RAW >= 3.0x`
4. legal leaf probability mass error `<= 1e-10`
5. 같은 parameter count와 initial-state SHA256
6. 같은 split SHA256, strict reload BPC error `<= 1e-9`, 모든 값 finite
7. trie prefix-free, 모든 stream transition legal, 모든 관측 bit 보존

하나라도 실패하면 `KILL_GIRH_COMPUTE_GATE`다. 같은 계열의 B, hidden, patch
길이, learning-rate 튜닝은 하지 않는다. 실패 뒤에는 GLIM 전체 역사와 함께
원인을 재감사하고 다음 가설부터 다시 세운다.

## 결과물

- `GLIM4_02_INFORMATION_RATE_HIERARCHY_LOCAL.py`
- `GLIM4_02_GIRH_ONE_GATE_RESULT_2026-08-27.json`
- `GLIM4_02_GIRH_ONE_GATE_MODELS_2026-08-27.pt`
- `GLIM4_02_GIRH_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-27.md`

