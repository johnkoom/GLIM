# GLIM4-P continuous search — Cycle 326

작성일: 2026-08-31  
판정: `NO_NEW_HYPOTHESIS__C5X_IS_REAL_LOCAL_LAW_NOT_NONLOCAL_PREDICTIVE_MEMORY`

```text
CODE = NOT_WRITTEN
TRAINING = NOT_RUN
CPU = NOT_RUN
GPU = NOT_RUN
```

## 질문

기존 자연자료 양성인 C5X Cross-Fit Residual Word-Bit Law가 Cycle226/325에서 요구한
source-query 양방향 공유법칙 `P`의 선행증거인지 다시 판별한다.

## 실제 구조

C5X 상태는 token/context ID나 embedding이 아니라 합법 문법경계에 정렬된 최근 256 raw
GLIM bit다. 법칙은 grammar node별 Boolean tree이며, 과거 완성 글자 1~8개의 같은 위치
bit/valid를 쓴다.

```text
JOINT = 최근 1..8글자
NEAR  = 최근 1..3글자
WORD  = 최근 4..5글자
FAR   = 최근 6..8글자
```

이름의 `WORD/FAR`는 단어 의미주소나 장기 관계가 아니다. 최대 최근 8글자의 고정창이다.
새 정보를 쓰고 나중 query로 선택 읽는 동적 기억상태도 없다.

## 양성은 실재한다

| train chars | TRUE char BPC | SHUFFLE char BPC | 전체 TRUE 우위 | TRUE residual 제거 손실 | SHUFFLE residual 제거 손실 |
|---:|---:|---:|---:|---:|---:|
| 25K | 7.065139 | 7.212141 | 0.147002 | 0.000611 | 0.000006 |
| 400K | 6.720204 | 6.919019 | 0.198815 | 0.003682 | 0.003426 |
| 1M | 6.681003 | 6.882338 | 0.201335 | 0.004699 | 0.004084 |

1M에서 residual 제거 CI95 low는 TRUE `+0.004175`, SHUFFLE `+0.003623` choice-bit BPC다.
따라서 residual lane 사용은 인과적으로 확인됐고 규모와 함께 커졌다.

## 전체 우위와 후보법칙 소유효과를 분리한다

`0.201335 character BPC` 전체 TRUE 우위에는 GLIM code의 문법·길이·국소 형식 우위가
포함된다. 이번에 찾는 `P`의 소유효과는 residual 법칙 자체가 SHUFFLE보다 더 준 부분이다.

```text
1M residual 소유차
  = 0.004699 - 0.004084
  = 0.000615 choice-bit BPC

문자당 12.94476 choice bit로 환산한 근사 상한
  = 0.000615 * 12.94476
  = 약 0.00796 character BPC
```

이는 Cycle325가 요구한 자연 residual relation entropy `>=0.03 BPC`보다 작다. 더구나
선택된 residual weight는 양 arm 모두 `WORD=0.25, FAR=0.0`이다. 즉 6~8글자 lane조차 최종
예측에서 선택되지 않았다.

## 여섯 메커니즘 감사

| 항목 | C5X | 현재 목표 판정 |
|---|---|---|
| State | 최근 256 raw bit와 문법경계 | 국소 고정창만 존재 |
| Write | 학습 때 tree split/leaf 고정 | runtime 사건 쓰기 없음 |
| Compose | grammar-node logit 합 | segment memory 합성 아님 |
| Read | 현재 node에서 tree 평가 | later query 선택읽기 없음 |
| Credit | OOF residual Newton fit | 국소 next-bit 오차만 배분 |
| LegalOutput | prefix-free 합법 문법 | 통과 |

`LegalOutput`과 국소 형식 예측은 성공했다. 동적 의미관계의 `Write/Compose/Read`는 없다.

## 기존 실패사와 대조

- GRB는 C5X 규칙을 LCC miss에 붙였지만 TRUE에서 `-0.007045 BPC`로 악화했다.
- LPCO는 LCC posterior를 static `f(last64)` Boolean/parity 규칙으로 압축하지 못했다.
- State-512는 추가 9~16글자 상태를 거의 쓰지 못했다.
- XOR 관계 확장은 실제 신호를 썼지만 canonical GLIM보다 SHUFFLE에서 더 강했다.

따라서 C5X 폭·깊이·창 길이를 늘리거나 LCC fallback으로 다시 붙이는 것은 봉인된 static
fixed-window rule family의 반복이다.

## 근본 구조·형식·공학 카드

```text
근본 구조:
  GLIM proper-part와 합법 경계는 국소 bit 선택을 유의하게 돕는다.

형식:
  고정 최근창 함수는 source 사건을 장기간 보존하고 later query로 복원하는 transducer가 아니다.

공학:
  작은 Boolean forest는 벡터 없이 동작하지만 tree 저장량과 평가만 제공하며 기억의 birth,
  persistence, selective retrieval을 제공하지 않는다.

GLIM 고유분:
  legal grammar + local aligned form law.

아직 없는 부분:
  nonlocal relation state + bidirectional route law + segment Compose.
```

## 최종 판정

```text
맞음:
  C5X는 현재까지 검증된 GLIM 고유 국소 예측 알고리즘이다.

틀림:
  C5X의 0.20 BPC 전체 우위를 장거리 의미·관계 기억법칙의 증거로 해석하는 것.

미확인:
  C5X의 합법 국소법칙과 충돌하지 않으면서 실제 사건을 작은 공유법칙+residual로 보존하는
  동적 비국소 알고리즘이 존재하는가.

판정:
  NO_NEW_HYPOTHESIS

실행 금지:
  C5X window/depth 확대, FAR 재튜닝, C5X-to-LCC fallback 재시도.
```

## 근거

- `GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_사전설계.md`
- `GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_LOCAL.py`
- `GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_SCALE_25K.json`
- `GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_SCALE_400K.json`
- `GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_SCALE_1M.json`
- `GLIM4_01_종합판정.md`
- `GLIM4_GRB_POST_EXPERIMENT_WHOLE_HISTORY_AUDIT_2026-08-26.md`
- `GLIM4_LPCO_POST_ORACLE_WHOLE_HISTORY_AUDIT_2026-08-26.md`
