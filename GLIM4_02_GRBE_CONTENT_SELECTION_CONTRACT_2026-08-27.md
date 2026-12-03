# GLIM4-02 GRBE 내용선택 수정 합성계약

날짜: 2026-08-27  
상태: 단 한 번의 재검증 전

## 왜 다시 합성을 하는가

첫 GRBE는 BPTT 없이 미관측 초·중성을 조립했지만, 봉인 checkpoint 인과감사에서 source
위치 이동이 `+2.91~+9.15 BPC`를 망가뜨렸다. marker를 지워도 `+0.64 BPC`만 나빠졌다.
따라서 첫 시험은 내용선택을 검증하지 못했고 고정 위치 지름길을 허용했다.

이번 판은 알고리즘·폭·학습률·epoch를 바꾸는 튜닝이 아니다. 시험지만 지름길이
불가능하도록 고쳐 `무엇을 기억할지 marker 내용으로 고르는가`를 한 번 판정한다.

## 고정 알고리즘

다음을 첫 GRBE와 완전히 같게 유지한다.

- 10,907-param 문자경계 macro LIF
- 합법 GLIM 실행사건 `(q,b)` 118개 고정선
- 문자 내부 recurrent update 0, 경계당 update 1
- `q` read row를 되돌리는 reciprocal local learning signal
- O(E) forward eligibility, `.backward()` 0
- H48, 80 epoch, batch64, LR 0.002, train/test repeat8
- TRUE/SHUFFLE/FROZEN_BODY 동일 초기값·순서

## 지름길 없는 표본

각 표본에는 다음 후보가 들어간다.

- marker 뒤의 정답 초성 source 1개
- marker 뒤의 정답 중성 source 1개
- 같은 형식의 오답 초성 source 2개
- 같은 형식의 오답 중성 source 2개
- 목표 앞 장거리 distractor 5개

여섯 후보 단위의 위치와 초/중 marker 순서는 매 표본 섞는다. 정답 source의 나머지
성분도 매번 바꿔 표면문자를 외우지 못하게 한다. 학습 layout은 짝수 permutation,
평가 layout은 홀수 permutation만 써 exact layout overlap을 0으로 만든다.

학습과 평가의 목표 초·중성 조합도 첫 시험처럼 완전 분리하되, 모든 초성과 중성은
학습에서 각각 본다. 길이일치 SHUFFLE는 같은 표본과 선택사건 수를 유지한다.

## 인과절제

학습된 TRUE checkpoint를 재학습하지 않고 평가에서 다음을 수행한다.

- `ZERO_MARKERS`: 두 marker 사건만 0으로 만듦
- `SWAP_MARKERS`: 초성/중성 marker를 서로 바꿈
- `ZERO_CHO_SOURCE`: 선택된 초성 source만 0
- `ZERO_JUNG_SOURCE`: 선택된 중성 source만 0
- `RESET`: target 직전 장기상태 초기화

marker 의미로 골랐다면 ZERO/SWAP marker가 모두 망가져야 한다. source와 RESET도
각각 망가져야 한다.

## 정확성 문턱

- 첫 GRBE exact gate 전부 재통과
- train/test 목표조합 overlap 0
- train/test layout permutation overlap 0
- TRUE/SHUFFLE prior shape·target bit 수·delay 완전일치
- median target delay 64 선택사건 초과
- 세 학습 팔 step-0 state 완전동일
- 현재 target bit 누출 0, strict reload 오차 0

## 성능 문턱

전부 만족해야 내용선택 PASS다.

- `SHUFFLE - TRUE >= 0.10` target BPC
- `FROZEN_BODY - TRUE >= 0.10` target BPC
- `RESET - TRUE >= 0.10` target BPC
- `ZERO_MARKERS - TRUE >= 1.00` target BPC
- `SWAP_MARKERS - TRUE >= 1.00` target BPC
- 선택된 초성/중성 source 제거가 각각 `>=1.00 BPC` 악화
- TRUE held-out bit accuracy `>=75%`
- `.backward()` 0, 시간축 activation 저장 0, 모든 값 finite

발화율 `<=50%`는 별도 sparse-state 문턱으로 계속 기록한다. 내용선택이 실패하면
희소화 실험은 열지 않는다. 내용선택이 통과하고 발화율만 실패할 때만 상태 불변량을
새로 설계한다.

## 주장 경계

PASS여도 인공 marker가 있는 미관측 조립 능력일 뿐 자연어 의미선택은 아니다. 다만
고정 위치가 아니라 관측된 GLIM 사건 내용으로 write/read를 고르는 최소 인과증거가 된다.
자연 corpus, Transformer/RWKV 우위, 신규성, 전력우위는 별도 검증 전부 미완료다.
