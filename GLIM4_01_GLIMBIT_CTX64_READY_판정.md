# GLIM4-01 GLIM-bit ctx64 — READY_FOR_APPROVAL

날짜: 2026-09-03
가설: 95 `GLIMBIT_CTX64_UNLOCK`
코드: `GLIM4_01_GLIMBIT_MATCHED_SCALING_LOCAL.py`

## 잠금 변경 (사용자 Plan 승인)

이 목표에서만 창64 퍼지/어텐션 허용.
문자 학습 임베딩 표·장부 확대·초중종 아이디 표는 계속 금지.
입력은 동결 GLIM v2 58비트 코드북 + 학습 bit→width 투사.

## READY 카드

```text
판정: READY_FOR_APPROVAL
채택한 성공 원리: 동적 문맥 관계 + query 선택 읽기 (창64 어텐션) —
  hyp 79–80·91에서 T64 기울기 여분의 본체
인과 사슬: T64 extra slope = 창64 → GLIM-bit 입력으로 같은 창을 열면
  1→10 Δg>0.400 가능 채널
근본 구조: 초중종 58비트 가역 코드워드 (glim_encoder v2)
형식: 고정크기 상태(창64×width), 장부 성장 없음
공학: T64 matched width256×6×heads8, tokens/step 4096, gpu1
과거 실패와 차이: 4-01 장부/exact64/choice-only가 아님.
  Embedding(V,d) 표도 아님. frozen bits + TF stack.
예상 관측: smoke 100k에서 finite BPC·strict load
TRUE/SHUFFLE/TOKEN: 코드북 hangul 행 치환 대조 (스케일 단계)
성공 문턱(스케일): 1→10·10→30 > T64 sheet + TRUE < SHUFFLE·TOKEN
즉시 중단: smoke gate FAIL / non-finite
예상 시간: smoke ~1–3분 (3060 Ti)
명령:
  python glim_gpu_cli.py smoke --job glimbit_t64_true_smoke --gpu 1
산출물:
  GLIM4_01_GLIMBIT_MATCHED_SMOKE_TRUE.json
  GLIM4_01_GLIMBIT_MATCHED_SMOKE_TRUE.pt
```

## 실행하지 않은 것

smoke / start / 1M·10M·30M. 스킬 §8 — 이 미리보기 뒤 **새 명시 승인**
(`ㄱㄱ` / `승인`) 전까지 GPU 없음.
