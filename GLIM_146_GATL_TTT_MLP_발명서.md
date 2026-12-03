# GLIM 146 — GATL-TTT

> **사전감사 판정: REJECT. GPU smoke만 유효하며 효능시험은 시작하지 않았다.**
> 핵심 dual-form TTT-MLP는 GLIM90에서 이미 직접 시험된 닫힌 축이었다.

## 한 줄 가설

mLSTM의 고정 선형 행렬 기억을 문맥마다 스스로 학습하는 작은 비선형 함수로 바꾸고, GLIM 58비트가 그 함수의 읽기·쓰기 경로를 직접 고르면 관계 압축의 차수를 올릴 수 있다.

## 무엇이 다른가

- 130/133처럼 과거 토큰을 별도 창이나 exact KV에 보관하지 않는다.
- 126처럼 반감기 바이어스만 바꾸지 않는다.
- 127처럼 φ를 key에 잔차로 더하지 않는다.
- 145처럼 옵티마이저를 갈아타지 않는다.
- 숨은 상태가 고정 `C` 행렬이 아니라, 시퀀스마다 초기화되어 현재 문맥으로 갱신되는 2층 MLP의 가중치다.

## 놓쳤던 가장 가까운 선행

- `GLIM_90_TTT_MLP_WEIGHT_STATE_DIRECT.py`: 같은 mini16 dual-form 2층 TTT-MLP, `v-k` 자기지도 표적, 학습률 gate, causal fast-weight state를 이미 직접 시험했다.
- GLIM90 결과: true BPC `9.6705`, owner-shuffle `9.6665`, RWKV `9.0538`. true φ 소유권도 없었고 RWKV보다 `0.6167 BPC` 나빴다. 판정은 `STOP_TTT_MLP_WEIGHT_STATE_NO_NUMERIC_REPAIR`.
- GLIM3-50B: shared-address binary fast-weight가 control보다 BPC는 `0.0548` 낮췄지만 semantic margin은 `0.0407` 악화되어 `SHARED_FAST_WEIGHT_NATURAL_REJECT`.
- 146은 큰 XL136 몸의 한 셀에만 넣고 GLIM hard mask를 더했다는 구현 차이는 있으나, 새 원리를 주장할 차이는 아니다.

## 수식

현재 GLIM 프레임에서 결정론적 양극 마스크 `m(φ_t) ∈ {-1,+1}^d`를 만든다.

`q'_t = R_q q_t ⊙ m(φ_t)`, `k'_t = R_k k_t ⊙ m(φ_t)`, `v'_t = R_v v_t`

빠른 문맥 함수는 `f_W(z)=W_2 GELU(W_1 z)`이고, 다음 정답을 보지 않고 현재 토큰의 자기지도 오차만 쓴다.

`ℓ_t(W)=1/2 || LN(f_W(k'_t)) - (v'_t-k'_t) ||²`

`W_{t+1}=W_t-η_t ∇_W ℓ_t(W_t)`

읽기는 mini-batch dual form으로 causal하게 계산한다. 오차가 0이면 경사도 0이므로 별도 sigmoid 문 없이 surprise가 곧 write gate다. 기존 mLSTM forget logit은 각 16토큰 청크 뒤 초기 함수 쪽으로 돌아가는 보존율로만 쓴다.

## 공정 계약

- 동일 cache/data/seed/order/T256/H768/12L/8heads/batch24/dropout0
- 동일 136 hybrid Muon outer optimizer
- 공통 파라미터 초기값 완전 동일
- 9번째 mLSTM cell의 memory backend 한 곳만 교체
- 정적 파라미터 오버헤드 5% 미만
- A=봉인 136, B=146을 각각 1,000스텝
- heldout mini-BPC `A-B >= 0.050`만 다음 50M 요청
- 미달이면 이 구현 종료. 50M·100M·200M·2G 자동 실행 금지

## 필수 자가검사

1. T256에서 미래 suffix를 바꿔도 prefix logit 불변. 청크 16 하나만 검사하면 무효.
2. 배치의 동일 문장은 다른 배치원소 상태에 오염되지 않음.
3. 2,247개 true φ가 routing mask에서도 충돌 없이 전부 구별됨.
4. q/k/v를 고정하고 φ만 바꾸면 fast read가 실제로 바뀜.
5. GATL 파라미터에 유한한 비영 경사가 도달함.
6. lookup embedding 및 next-token target inner leak 없음.

## 주장 경계

1,000스텝 PASS도 발명 완성이 아니다. 짧은 문맥에서 신호가 있다는 뜻뿐이다. 50M 절대값, 50→100 기울기, true-vs-shuffled φ 소유권, 문장 의미, 2G 1.5는 각각 별도 시험이다.

## 실제 실행 기록

- CPU/GPU self-test: 주소 2,247개 충돌 0, 공통 초기 파라미터 오차 0, lookup 0, gradient live.
- CUDA 3-step smoke: PASS, peak 4.24 GiB, 약 0.85 step/s.
- A136 재현: step200 loss `2.9108`, step400 loss `2.6138`로 봉인 로그와 일치.
- Grok 사전감사에서 GLIM90 중복과 계약 결함을 확인하여 PID를 검증 후 중지.
- B146은 학습을 시작하지 않았다. 따라서 BPC gain, 50M, slope에 관한 효능 결론은 없다.
