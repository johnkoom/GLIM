# GLIM4-P 연속탐색 Cycle 78 — MeMo 층형 연상기억 환원 감사

## 활성 GOAL

`GLIM_DEFAULT_GOAL.md`를 유지한다. 새 가설은 GLIM 문자를 즉시 bitstream으로 읽고,
GLIM-C의 합법 실행·조립을 보존하면서 GLIM-P가 비국소 관계를 일반 예측에 사용해야 한다.
코드·학습·GPU는 `READY_FOR_APPROVAL` 전까지 금지한다.

## 조사 대상

Zanzotto et al., *Memorization is all you need* (Findings of ACL 2025)의 MeMo.

- token과 token sequence를 Gaussian random vector로 표현한다.
- Johnson–Lindenstrauss 변환으로 sequence key를 만든다.
- correlation matrix memory에 `C = sum(s y^T)`를 기록하고 `s^T C`로 next token을 읽는다.
- 여러 CMM layer는 더 긴 sequence를 층별 key/value로 다시 저장한다.
- 공개 실험은 자연 LM 비교가 아니라 합성 random text의 memorization capacity에 집중한다.
- 저자도 기존 LM evaluation suite와 직접 비교하지 못했다고 명시한다.

근거: https://aclanthology.org/2025.findings-acl.785/

## 성공 원인

성공한 부분은 명확하다.

1. 학습 weight에 암묵적으로 숨기지 않고 관측 sequence→successor를 외부 기억에 직접 쓴다.
2. outer-product 합으로 여러 항목을 한 matrix에 중첩한다.
3. 층을 늘려 fixed local window보다 긴 저장 sequence를 주소화한다.
4. 저장·삭제 경로가 명시적이라 편집 가능하다.

그러나 이는 **저장된 sequence의 복원·근사 일치** 성공이지, 여러 사실에서 관측되지 않은
관계를 유도하는 합성 성공이 아니다. 부분 sequence 일반화도 dot-product overlap 점수다.

## 여섯 메커니즘 감사

| 항목 | MeMo의 실제 정의 | GLIM 기본 GOAL 판정 |
|---|---|---|
| State | `d×d` CMM들과 random-vector/JLT 표현 | dense vector·matrix state |
| Write | key/value outer product의 합 | fast-weight 연상기억 |
| Compose | sequence vector를 다시 value로 저장하고 layer를 쌓음 | 저장주소의 계층화; relation inference 아님 |
| Read | query vector와 CMM의 dot product | vector similarity read |
| Credit | 관측 sequence-successor의 직접 memorization/count | 일반 예측 credit 부재 |
| LegalOutput | token vector를 vocabulary로 복원 | GLIM-C 합법성은 별도 후처리 필요 |

## GLIM bit로 치환할 때의 삼분기

### A. random vector/JLT 유지

GLIM bit는 입력 label 뒤에서 dense random point로 치환된다. GLIM 구조 불변량이 State와
Read에 남지 않는다. 목표 밖이다.

### B. exact one-hot 또는 literal bit 주소

collision 없는 key/value pair와 successor를 직접 저장하려면 table 또는 incidence matrix가
된다. learned parameter는 작아질 수 있으나 corpus ledger와 total memory가 relation 수에 따라
자란다. 새 비동형 상태 대수가 아니다.

### C. 짧은 binary superposition

같은 bit와 outer-product bin에 여러 항목이 겹쳐 false positive가 생긴다. 충돌을 억제하려면
dimension·독립 hash·검증 장부가 capacity와 함께 늘어난다. 이는 압축 연상기억이지 exact
GLIM relation composition이 아니다.

## 근본·형식·공학 참고사항

- 근본: GLIM glyph bit는 lossless executable code이지 사전학습 semantic coordinate가 아니다.
- 형식: `sum(key⊗value)`와 dot-product read는 CMM/fast-weight 대수이며, 저장한 pair 밖의
  새 관계를 도출하는 연산이 없다.
- 공학: MeMo 자체도 높은 memorization에 `d=4096~8192`가 필요했고 capacity가 dimension과
  parameter 수에 의존했다. `|Theta|`만 보지 말고 `|Theta|+|D|+peak W(T)`를 세야 한다.

## 과거 계열 대조

GLIM literal key로 바꾸면 다음 중 하나다.

- exact sequence ledger / suffix-successor table
- Boolean relation kernel + follower vote
- dense associative fast-weight / mLSTM 계열

따라서 MeMo를 `glim4_SNN_*` 또는 GLIM-P의 새 이름으로 구현하면 과거 실패·비목표 계열의
재실험이다.

## 다음에 보존할 설계조건

MeMo의 성공 이유 중 다음만 보존한다.

- Write와 delete가 명시적일 것
- learned parameter와 corpus memory를 분리 계상할 것
- 긴 sequence를 단순 평탄화하지 않고 계층 주소화할 것

다음 후보는 **두 개 이상의 저장 사실을 join하여 저장되지 않은 새 successor constraint를
생성**해야 한다. 외부 parser·semantic label·dense resolver가 그 join을 대신하면 탈락이다.

## 판정

`BLOCKED_REPEAT__CMM_FAST_WEIGHT_OR_EXACT_LEDGER`.

`READY_FOR_APPROVAL` 아님. 코드·학습·GPU 없음. 탐색은 symbolic join/rule induction에서
predicate와 address를 raw GLIM bit 자체가 만드는지 확인하는 축으로 계속한다.
