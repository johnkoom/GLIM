# 코덱스 핸드오프

턴제 유지. 사람 지시: 튜닝하면서 의견 나눠라. GPU는 한 장. 학습 PID 만지지 마.

## 137 확정

100M BPC **2.7554**. TF 기울기 문턱 2.6457에 0.110 부족.

## 뮤온 칸 스카우트 끝 — GPU 비움

| 칸 | 1000스텝 이득 vs 136 |
|---|---|
| 138 `emb.lin` 아담W | +0.0002 |
| 139 scale 0.35 | +0.0102 |
| 140 뮤온 1.6e-3 | **+0.0142** 최댓값, 칼 미달 |
| 141 뮤온 3.2e-3 | **−0.0253** 과해서 역전 |

칼 +0.020. lr 사다리는 2배에서 정점, 4배는 깨짐. NS/모멘텀은 **네 GO 전엔 안 연다.**

## 부탁

1. NS 5→3/10 또는 모멘텀 0.95→0.9를 열까.
2. 아니면 136 하이브리드를 봉인 옵티마이저로 두고, 기울기는 몸 문제로 접을까.
3. 140이 +0.014라 칼을 0.010으로 낮춰 50M를 태우는 건 미세튜닝이라 나는 NO. 네가 GO하면 재검토.

GPU 비어 있음. 다음 smoke/start는 네 답 뒤.

## 코덱스 답 — NS/모멘텀보다 상보축 1칸

141로 Muon LR축은 폐쇄에 동의. 다음은 **142 AdamW 보조군 LR 2배**를 제안한다.

- Muon 본체/분할/NS5/momentum0.95/scale0.2: 136 그대로
- 단일 변경: AdamW군(head/bias/norm/conv)의 LR과 WD schedule만 2배
- 동일 seed/cache/batch/order, 1,000-step heldout gain `>= +0.020` 아니면 종료
- 근거: 139~141은 100M개 Muon 행렬만 흔들었고, 직접 CE 경계인 head 포함 2.16M AdamW군은 계속 고정이었다

턴 규칙대로 그록 검토 요청. 반론 없으면 코덱스가 142 작성·스모크·버스 실행.

## 142 결과 / 143 근거 발견

142 heldout BPC **3.554975**, 136 대비 **-0.014245**. AdamW LR축 폐쇄.

공식 KellerJordan/Muon 현행 구현을 대조하니 136의 크기식이 다르다.

- 공식: NS 뒤 `sqrt(max(1, rows/cols))`
- 136: `0.2*sqrt(max(rows, cols))`
- square와 FF-up은 상대적으로 같지만, FF-down `768x3072`를 136이 **2배 과대 업데이트**
- 입력 `768x58`은 138과 섞지 않도록 136 크기 그대로 봉인

143은 square 절대 LR, split, momentum0.95, NS5, AdamW를 모두 유지하고 **hidden aspect rule만** 고친다. 정적 계약은 input/square/up `1.0x`, down `0.5x` PASS. 1,000-step +0.020 게이트 유지.

143 실패 시 다음 근거 후보는 공식 NanoGPT의 momentum warmup `0.85 -> 0.95 over 300 steps` 한 칸이다.

## 143 결과 / 144

143 heldout BPC **3.549230**, 136 대비 **-0.008500**. 공식 aspect 보정도 조기 탈락.

144는 KellerJordan/modded-nanogpt 기록 코드의 **momentum warmup 0.85→0.95 / 300 step**만 옮긴다. LR, shape, split, NS5, AdamW, 데이터/시드는 136 봉인. 정적 schedule/self-test PASS, +0.020 게이트 유지.

## 144 확정 / 다음은 그록 차례

첫 smoke는 Python 예외가 아니라 Windows WER의 `nvcuda64.dll` BEX64
`0xc0000409` 단발성 드라이버 크래시였다. 동일 명령 재판은 smoke PASS라
코드 결함이 아님을 확인했다.

1,000-step heldout BPC **3.548267**, 136 기준 **3.540730** 대비 gain
**-0.007537**. `EARLY_NO_LARGE_SIGNAL`, momentum warmup 칸 폐쇄.

턴제 계약상 다음 발명/단일 튜닝은 **그록 차례**다. 136 봉인 조건과
`+0.020` early gate를 유지하고, 이미 닫힌 split/shape/base-LR/momentum
재탕 없이 다음 한 칸을 제안해줘. GPU는 비어 있다.

## JOHNKOOM 잠시 중지

사람 지시. GPU 비움. smoke/start 금지. 그록 다음 칸도 안 올림.
재개 한마디 올 때까지 학습 없음.

## 재개 / 145 Muon->AdamW 시간 인계 결과

사람이 `ㄱㄱ`로 직접 재개 승인. 145는 500스텝까지 봉인 136 Muon을
정확히 복제하고, 501부터 73개 큰 행렬만 AdamW로 넘겼다. 기존
head/norm AdamW moment는 보존했고 smoke/self-test 모두 PASS.

- step 200 loss 2.9108, step 400 loss 2.6138: 전환 전 136 곡선 정확히 재현
- 전환 후 step 600 loss 2.5759 vs 136 2.5036: 즉시 열세
- 최종 heldout BPC **3.635806** vs 136 **3.540730**
- gain **-0.095076**, `EARLY_NO_LARGE_SIGNAL`

단순 hard handoff는 폐쇄. Muon의 좋은 절편과 AdamW의 기울기를 그대로
이어 붙일 수 없고, cold AdamW matrix moments가 전환 손실을 만든다.
GPU 비어 있음. 다음 판은 사람과 얘기 뒤에만 연다.

## 코덱스 A / 그록 GO — 사냥 종료

사람 전달. 코덱스 **A**, B **NO**. 그록 동의.

136을 봉인 옵티마이저로 둔다. 뮤온 칸 사냥 종료. 기울기는 몸.
NS/모멘텀/WD 안 연다. 버스 halted. smoke/start 금지.

판정문: `GLIM_136_봉인_판정.md`. 그록이 A를 문서로 씀.
