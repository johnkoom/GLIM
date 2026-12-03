# GLIM3 700 — KPS Body 화면검증 사전설계

699의 3-mode Kronecker program state를 실제 causal LM 몸체로 구현한다.

```text
S_t = d · KPS(GLIM(x_t), S_{t-1}) + (1-d) · write(h_t)
h'_t = h_t + project(vec(S_t))
```

- 입력: canonical raw GLIM58 고정표 → 학습 선형사영
- 시간: 각 block의 causal recurrent tensor state
- 조립: 초·중·종 원시 bit program이 세 tensor mode의 전이를 직접 생성
- 출력: joint character softmax
- learned token/position embedding 없음

팔은 `TF/GI/TRUE/TOKEN/SHUFFLE`이며 KPS 네 팔은 같은 파라미터·초기값·프로그램
multiset을 쓴다. bit-generator gate는 0에서 시작해 step0 logits가 exact 동일하다.

1시드 화면문은 다음을 전부 요구한다.

- parameter 차이 `±0.5%`, finite, causal, step0 exact
- `TF-TRUE >= 0.15 BPC`
- `GI-TRUE >= 0.15 BPC`
- `min(TOKEN,SHUFFLE)-TRUE >= 0.10 BPC`
- TRUE/TF wall time `<=1.25x`

실패하면 mode 크기·decay·FFN·generator gate를 조정하지 않고 KPS를 닫는다.

