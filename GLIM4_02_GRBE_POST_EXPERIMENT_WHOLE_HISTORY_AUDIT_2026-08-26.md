# GLIM4-02 GRBE 합성실험 후 전체 실패사 감사

작성일: 2026-08-26  
엄격 판정: `LOCAL_CREDIT_AND_COMPOSITION_PASS__SPARSE_AND_CONTEXT_SELECTION_FAIL`

## 직접 판정

사전등록 성능문 6개 중 5개를 통과했고 발화율 하나를 실패했다.

| 항목 | 결과 |
|---|---:|
| 파라미터 | 10,907 |
| 학습 backward / 시간축 activation 저장 | 0 / 0 |
| held-out TRUE target BPC | **1.250521** |
| SHUFFLE target BPC | 45.032310 |
| RESET target BPC | 13.267943 |
| FROZEN_BODY target BPC | 5.330495 |
| SHUFFLE-TRUE | **+43.781789** |
| RESET-TRUE | **+12.017422** |
| FROZEN_BODY-TRUE | **+4.079974** |
| TRUE bit accuracy | **98.17%** |
| TRUE 발화율 | **52.70%** — 문턱 50% 실패 |
| strict reload BPC 오차 | 0 |

따라서 계약상 PASS로 바꾸면 틀린다. 최초 판정 때는 sparse-spike 하나만 실패한 것으로
보였지만, 봉인 checkpoint의 후속 인과감사에서 문맥선택도 실패한 것으로 확인됐다.

## 새로 성립한 것

1. 문자 내부 선택시계와 문자 장기시계를 처음으로 분리했다. 과거 121.4 선택사건은
   장기상태를 121회가 아니라 문자경계 10회만 갱신했다.
2. 선택상태 `q`의 실제 읽기 행을 비트오차의 reciprocal learning signal로 사용했다.
   순간 state gradient와 수식 오차는 정확히 0이었다.
3. eligibility는 표본당 64,128 byte로 지연길이와 무관했고 학습 `.backward()`는 0회였다.
4. 동결 몸통이 5.330495인데 학습 몸통이 1.250521이므로, 결과를 랜덤 reservoir와
   출력학습만으로 설명할 수 없다.
5. RESET과 길이일치 SHUFFLE이 크게 무너졌으므로 먼 상태와 canonical GLIM 조립을 둘 다
   실제로 사용했다.

이로써 `문자경계 시계 + BPTT 없는 장거리 credit + 미관측 성분조립`은 고정 배치
합성과제에서 성립했다. 일반 문맥선택까지 닫혔다고 확대하면 틀리다.

## 후속 인과감사 — 숨은 위치 지름길

봉인 checkpoint를 재학습하지 않고 입력 위치만 바꿨다.

- 초성 source 제거: `+7.622976 BPC` 악화
- 중성 source 제거: `+9.567072 BPC` 악화
- recurrent weight 제거: `+2.617978 BPC` 악화
- 두 marker 제거: `+0.636405 BPC`만 악화
- 총 길이는 같게 두고 source 위치 분산: `+2.913826 BPC` 악화
- source를 뒤로 이동: `+9.145658 BPC` 악화
- 초성/중성 역할 순서 교환: `+6.090656 BPC` 악화

즉 source 내용과 recurrent 상태는 실제로 썼지만, 무엇을 고를지는 marker 의미보다 고정
위치에 크게 의존했다. 기존 합성자료가 marker와 source 위치를 항상 같게 둔 것이 원인이다.
따라서 `context selection PASS` 주장은 철회한다.

## 엄격 실패 원인

학습된 상태가 sparse spike code가 아니라 고발화 attractor를 만들었다.

- 48개 뉴런 중 24개가 50% 초과 발화
- 뉴런별 중앙 발화율 49.14%, 최댓값 90%
- 평균 막전위 절댓값이 경계 1의 0.456에서 경계 10의 2.931로 계속 증가
- 후반 recurrent 입력 절댓값 약 0.65가 일반 입력 약 0.31보다 큼
- held-out state 절댓값 최댓값 11.55

즉 고감쇠 상태와 recurrent feedback이 정보보존을 dense 지속활성으로 해결했다. 이는
정확도 성공이지만 SNN의 희소성·전력 주장을 무효화한다. bias나 decay를 조금 낮춰 다시
돌리는 것은 사전계약상 금지한다.

## 과거 계보와의 종합판정

- GLIM2 LIF 실패와 다르다. 그때는 LIF가 문자 인코더 장식이고 RWKV가 문맥을 계산했다.
  이번에는 외부 순환몸통 없이 경계 스파이크 상태가 직접 계산했다.
- 700/701 tensor recurrence와 다르다. 그 계열은 TOKEN이 TRUE를 이겼지만 이번에는
  길이일치 SHUFFLE가 붕괴했다.
- GLIM3-155와 다르다. 주소별 성공횟수 장부가 없고 가중치는 고정 크기다.
- AQGP/QOR와 다르다. 출력보정만이 아니라 input/recurrent 몸통이 국소 흔적으로 학습됐다.
- 일반 e-prop 원리는 차용했다. 따라서 e-prop 자체의 신규성은 주장하지 않는다.

부모 PLSB는 같은 합성 split에서 15,547 params, BPC 5.311710, 정확도 87.12%, 발화율
14.22%였다. GRBE는 더 작고 훨씬 정확했지만 입력시계를 경계 단위로 바꿨으므로 이것만으로
SNN 일반 우위라고 말하면 틀리다. 동파라미터 RWKV의 6.547867도 참고치일 뿐 자연어 우위가
아니다.

## 남은 근본 경계

이 시험은 GLIM 조립법과 같은 미관측 초·중성 합성과제다. 자연 한국어에서 큰 GLIM
소유 신호가 있다는 증거는 아니다. 기존 자연 증거는 TRDG 0.07402 BPC, QOR 0.00487 BPC,
phase-tied 진단 0.08973~0.09270 BPC 수준이다. 따라서 자연 GPU 학습은 계속 금지한다.

## 다음 가설 조건 — 아직 실행하지 않음

WTA/Top-k만 붙이는 안은 상태포화만 가릴 뿐 문맥선택을 해결하지 않는다. WTA와 eligibility
결합도 기존 일반 SNN 계보다. 따라서 두 번째 실행은 먼저 **위치가 아니라 marker 내용으로
초·중성 source를 고르는 수정 합성시험**이어야 한다.

- marker-source 묶음 위치와 초/중 역할 순서를 표본마다 바꿈
- 같은 형식의 가짜 source들을 함께 넣어 위치만으로 정답을 못 고르게 함
- held-out 초·중 조합과 held-out layout을 동시에 평가
- `q` reciprocal learning signal과 O(E) eligibility는 그대로 유지
- marker 제거·교환 인과절제에서 반드시 붕괴해야 선택 성공으로 인정

이 선택문을 통과한 뒤에만 별도 phase-competition으로 희소성을 다룬다. 둘을 한 번에
바꾸면 실패 원인이 다시 섞이므로 금지한다.

## 산출물

- 계약 SHA256: `3C6BA3926B5B26C9381328F03AF7B0C20E6BFDBA8822B6D670FDD370F169E4E7`
- 코드 SHA256: `7FBF680B73E55799C67058C89A15ECEEC4DA96CE76A3F1578355F02C1DF21F60`
- 권위 audit SHA256: `93D3A7002FFEC569768E9F7ED8366436F99589354284067F676E181FDFD4D8F5`
- 결과 SHA256: `966A644EB0A6E8E7F27AC41BFBCF3007E1D99CB16290CB30B910CF242A7B80CA`
- checkpoint SHA256: `87431A54EDD0EC2BB063F1E9F3983589B27B5507B929B89EB15EA282FE392335`
- 문맥선택 인과감사: `GLIM4_02_GRBE_CONTEXT_SELECTION_CAUSAL_AUDIT_2026-08-27.json`

초기 `GLIM4_02_GRBE_AUDIT_2026-08-26.json`은 학습 read-gradient indexing 오류 수정 전
코드의 audit라서 폐기하지 않고 보존하되, 판정 근거는 `AUDIT_V2`만 사용한다.
