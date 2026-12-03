# GLIM4-02 GRBE 이후 다음 가설 감사

작성일: 2026-08-27  
판정: `REJECT_WTA_ONLY__AUTHORIZE_ONE_CONTENT_SELECTION_SYNTHETIC_REPAIR`

## 새로 드러난 실제 병목

GRBE는 BPTT 없이 source 성분을 멀리 운반하고 미관측 음절을 조립했다. 그러나 후속
인과감사에서 marker 둘을 지워도 BPC 악화가 `0.636405`뿐이었고, 같은 길이에서 source
위치만 바꾸면 `+2.913826~+9.145658 BPC` 악화했다. 모델은 무엇을 기억할지 marker
내용으로 고른 것이 아니라 고정 위치를 크게 이용했다.

따라서 남은 순서는 다음이다.

```text
내용 기반 write/read 선택
-> 상태 희소화
-> 자연 동조건 비교
```

희소화부터 하면 위치 지름길을 sparse code로 다시 포장할 뿐이다.

## WTA/Top-k 단독안 판정

경계마다 top-k만 발화시키면 52.70% 발화율은 기계적으로 낮아지고 포화도 막을 수 있다.
하지만 다음 이유로 두 번째 실험 후보가 아니다.

1. 어떤 source가 관련 있는지 정하는 정보가 추가되지 않는다.
2. recurrent WTA는 일반 HMM/attractor/competitive-coding 계열이고 GLIM 고유 상태가 아니다.
3. WTA와 eligibility trace 결합도 이미 알려진 일반 SNN 학습구조다.
4. 현재 실패의 더 큰 구멍인 위치 이동 `+9.15 BPC`를 고칠 인과식이 없다.

따라서 threshold, bias, decay, top-k 비율을 바꾸는 실행은 금지한다.

## 허가하는 단 하나의 수정 합성가설

알고리즘은 GRBE 그대로 두고 시험지만 지름길이 불가능하게 고친다.

- 정답 초성 source와 중성 source 앞에만 역할 marker를 둔다.
- 같은 모양의 오답 초성/중성 source를 함께 둔다.
- 두 marker-source 묶음과 오답 source의 위치·역할 순서를 표본마다 섞는다.
- 학습/평가 초중성 조합은 계속 완전 분리한다.
- 평가 layout seed도 학습과 분리한다.
- 목표 앞에는 최소 64 선택사건 지연을 둔다.

같은 10,907-param GRBE, 같은 80 epoch, 같은 local eligibility를 그대로 쓴다. 이 판에서
TRUE가 SHUFFLE/FROZEN/RESET을 이기고 marker 제거·역할교환에 실제로 무너지면 처음으로
`내용 기반 GLIM 선택`을 인정한다. 실패하면 GRBE는 위치고정 조립기로만 보존한다.

## 문헌·계보 경계

- 일반 e-prop: <https://www.nature.com/articles/s41467-020-17236-y>
- WTA sparse neural hash: <https://www.nature.com/articles/s41467-022-33577-2>
- recurrent WTA: `GLIM4_01_POST_DHBA_NONMONOTONE_STATE_TRILEMMA_2026-08-26.md`의
  HMM/WFA/attractor 환원과 동일 범주

WTA 자체나 e-prop 자체는 GLIM 발명으로 세지 않는다. 이번에 검증할 새 부분은
`canonical (q,b) 부분구조 + reciprocal local credit`가 위치가 바뀌어도 marker가 지정한
성분을 골라 미관측 조합으로 결속할 수 있는지다.
