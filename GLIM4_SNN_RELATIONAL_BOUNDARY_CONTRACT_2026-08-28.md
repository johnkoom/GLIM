# GLIM4_SNN Relational Boundary CPU self-test 계약

작성일: 2026-08-28  
상태: `SEALED_CPU_SELFTEST_ONLY`

## 질문

PLSB/GRBE의 anonymous additive LIF state를 확대하지 않고, 문자경계 signed spike가
주소-내용 관계행렬을 쓰고 현재 query로 선택해 읽는 상태가 다음 형식문을 만족하는가?

## 고정 구조

- 입력: GLIM 240-state/59-choice prefix-free 프로그램의 `(q, bit)` 사건
- 문자표: 없음. 문자별 학습 embedding/row 없음
- 문자 내부: 선택사건을 dendritic membrane에 누적하고 경계에서 signed spike 한 번 생성
- 장기 상태: head별 감쇠 관계행렬 `C`, normalizer `n`, log-time decay
- 출력: 59 choice logits의 합법 GLIM path product
- 학습: 이번 단계 없음
- GPU: 이번 단계 사용 금지

## 여섯 식

```text
State:   S_t={C_t^r,n_t^r,F_t^r}+boundary membrane/adaptation
Write:   C_t^r=f_t^r C_(t-1)^r+g_t^r k_t^r(v_t^r)^T
         n_t^r=f_t^r n_(t-1)^r+g_t^r k_t^r
Compose: F_AB=F_B F_A, C_AB=F_B C_A+C_B, n_AB=F_B n_A+n_B
Read:    h_t^r=(q_t^r)^T C_t^r/max(|(q_t^r)^T n_t^r|,epsilon)
Credit:  이후 자연학습에서 surrogate BPTT; 이번 self-test에는 optimizer step 0
Output:  forced transition=1, choice transition=Bernoulli, legal leaf mass=1
```

## 통과문

전부 통과해야 다음 GPU smoke를 설계한다.

- 문법 `11,185/240/59`, prefix-free
- `S(A++B)=Compose(S(A),S(B))` 최대오차 `<=1e-6`
- address/content/query 제거가 각각 read를 바꿈
- query-before-observe 현재 read 오차 `0`
- 관측값 변경 뒤 상태 차이 `>0`
- legal leaf mass 최대오차 `<=1e-10`
- single/batch 최대오차 `<=1e-6`
- 모든 상태와 logit finite
- 작은 실모델 parameter count와 분석식 완전일치
- H768/12L/8H/FF3993 분석 count가 102,174,855에서 `0.5%` 이내
- 문자 lookup, 외부 pretrained weight/embedding/teacher `0`

## 실패 처리

하나라도 실패하면 `SEALED_FAIL`이다. width, LR, decay, threshold, seed를 바꿔 자동 재시도하지
않는다. 코드·환경 오류라는 별도 증거가 있을 때만 정확한 재시도 범위를 다시 승인받는다.

## 실행

```text
D:\글림파일들\.python312\python.exe -X utf8 D:\글림파일들\GLIM4_SNN_RELATIONAL_BOUNDARY_50M_LOCAL.py --self-test
```

예상 산출물:

```text
D:\글림파일들\GLIM4_SNN_RELATIONAL_BOUNDARY_SELFTEST.json
```
