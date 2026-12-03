# GLIM 149 - Structural-Lane Matrix Memory (SLMM)

## 가설

GLIM630에서 실제 글자에 배치된 종성 구조 13그룹(한글 payload 길이 12종 +
비한글 공용 1그룹)은 matched shuffle을
3시드 모두 이겼다. mLSTM의 병목은 모든 관계를 한 행렬에 합쳐 생기는 간섭이다.
따라서 종성 길이를 의미벡터로 쓰지 않고, 관계행렬의 **고정 주소 레인**으로 쓴다.

```text
g_t = remap(jong_payload_length(phi(x_t))) in {0,...,12}

C[g,t] = f[t,g] C[g,t-1] + 1[g=g_t] i_t k_t v_t^T
n[g,t] = f[t,g] n[g,t-1] + 1[g=g_t] i_t k_t

o_t = sum_g a[t,g] q_t^T C[g,t]
      / max(abs(sum_g a[t,g] q_t^T n[g,t]), exp(-m_t))
```

`a[t,g]`와 `f[t,g]`는 query에서 계산한다. 두 경로는 0으로 초기화한다.
그러면 모든 `a=1`, 모든 `f[t,g]=f[t]`이고 13개 레인의 합은 봉인 mLSTM 한
행렬과 정확히 같다. 학습이 필요할 때만 레인별 읽기와 망각이 갈라진다.

## 왜 기존 칸의 재탕이 아닌가

- 126은 한 행렬의 head별 초기 망각 bias만 바꿨다. 149는 상태 자체를 13개로
  분리한다.
- 127은 GLIM을 key에 더했다. 149는 key geometry를 건드리지 않고 write state의
  소유권을 분리한다.
- 130/133은 토큰 KV를 창/cache에 보존했다. 149는 선형 행렬 상태이며 streaming
  상태는 `13 x C`다.
- 148은 count-memory의 문맥 backoff였다. 149는 end-to-end 본체 관계 기억이다.
- 630은 frozen output residual이었다. 149는 그 3시드 소유권 신호를 본체의
  interference partition으로 옮긴다.

## 대조와 게이트

```text
A = 오늘 재현된 봉인 GLIM136 Muon step1000, BPC 3.5407300159
B = true GLIM jong-length SLMM, 같은 초기화/배치/스케줄, step1000
C = 빈도 rank-bin 안에서 길이 labels를 순열한 SLMM
```

- `A-B >= 0.050 BPC`가 아니면 즉시 종료한다.
- 위를 넘을 때만 C를 학습한다.
- `C-B >= 0.020 BPC`도 넘어야 GLIM 소유권 예비 PASS다.
- PASS여도 50M, 3-shuffle, 3-seed, 100/200M은 별도다.

## 주장 경계

GLIM 길이 그룹은 새 정보를 추가하지 않는다. 성공해도 주장은 “GLIM의 고정
구조 분할이 mLSTM 관계 간섭을 줄이는 유용한 귀납편향”까지다. BPC 1.5,
Transformer slope, 의미 이해, bitwise 실행을 자동으로 주장하지 않는다.
