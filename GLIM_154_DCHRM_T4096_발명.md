# GLIM 154 DCHRM-T4096 발명서

작성일: 2026-08-22

## 질문

고정 크기 mLSTM 행렬이 관계를 한 상태에 겹쳐 쓰는 병목을, 문맥 길이와 함께
기억 은행 수가 `O(log T)`로 자라는 계층 관계기억으로 넘을 수 있는가?

이 판은 닫힌 어휘 GLIM 소유권을 다시 묻지 않는다. 151-153에서 실제
초중종 주소는 빈도 일치 셔플을 이기지 못했다. 154는 150의 합성 장기회상
양성을 자연어의 학습 가능한 관계 잔차로 옮기는 범용 scaling-memory 판이다.

## 수식

256토큰 봉인 XL 몸은 그대로 두고, 32토큰 관측 블록마다 본체 surprise가 큰
관계 `(h_s, h_{s+1})` 여덟 개를 쓴다.

```text
M_0 <- topS{(h_s, h_{s+1}), surprise_s}

M_{l+1} <- Compress(M_l(old) union M_l(new))
             when two equal spans meet by binary carry

r_t = sum_l sigmoid(g_l(h_t)) softmax(q_t K_l^T) V_l

logit_t = Head(h_t) + a Head_no_bias(W_o r_t)
a = 0.5 tanh(raw_strength),  raw_strength(0)=0
```

살아 있는 은행과 읽기 비용은 `O(log T)`, 각 은행 슬롯은 8개로 고정한다.
현재 블록을 읽은 뒤에만 쓰므로 미래 정답 누설은 없다.

## 고정 계약

- 본체: GLIM136 H768x12 XL+Muon 50M 체크포인트, 전부 동결
- 본체 입력: GLIM58, 외부 pretrained/teacher/embedding 없음
- 문맥: T4096, 본체는 T256 청크 16개로 동일하게 실행
- GPU: 2번 카드 RTX 3060 Ti만. visible `cuda:0` 이름을 self-test로 확인
- 학습: sidecar만 1,000 step
- 대조: 같은 체크포인트의 sidecar 없는 본체
- step0: 본체 logits와 bit-exact 동일
- 판정: heldout T4096 gain `>= 0.050 BPC`만 승격

## 판정

- `PROMOTE_JOINT_T4096_SCALING_MEMORY`: +0.050 이상. 멈추고 사람에게 보고
- `EARLY_NO_LARGE_SIGNAL`: +0.050 미만. 슬롯/문턱 사후튜닝 없이 닫음

## 주장 경계

이 판은 GLIM 고유성, joint 50M, 100/200M slope, 2G, 의미 이해, BPC 1.5를
주장하지 않는다. 성공해도 다음 단계는 별도 승인을 받은 joint T4096 학습이다.

