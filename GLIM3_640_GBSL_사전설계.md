# GLIM3 640 — GBSL 사전설계

## 발명

**GLIM Body-Surprise Ledger (GBSL)** 는 GLIM 부분주소별 관측 빈도를 저장하지
않는다. 동결 몸통이 그 주소에서 예상한 다음 합법 몫 질량과 실제 관측 질량의
차이만 누적한다.

```text
O[k,q] = sum 1[target quotient = q]
E[k,q] = sum P_body(quotient=q | causal context)
R[k,q] = clip(log((O[k,q]+alpha)/(E[k,q]+alpha)))
```

support와 표준화 surprise가 고정 문턱을 넘은 주소만 생성한다. 평가 때는 가장
깊은 활성 주소 하나를 골라 joint token logit에 몫별 잔차를 더한다.

```text
logit'(y) = logit_body(y) + lambda * R[k, quotient(y)]
```

몫 내부 token odds는 정확히 보존된다. 정답, 후보목록, hidden 주입, 외부 모델,
teacher, embedding은 없다.

## 638 및 기존 계보와 차이

- 611~613: body와 n-gram 확률을 다시 섞음. 640은 body가 틀린 질량만 잔차화.
- 638: 모든 부분주소의 후속분포를 사용. 640은 body-surprise 유의 주소만 생성.
- 632~634 QOR: 전역 hidden 함수. 640은 가변 깊이 GLIM 문맥주소의 통계 장부.
- 639/422P: 학습형 bit head. 640은 학습 head와 body 변경이 없음.

## 팔과 관문

```text
A body only
B token-ID exact-context surprise ledger
D true onset+coda GLIM-context surprise ledger
E frequency-band matched-shuffle context ledger
```

다음 몫은 우선 종성 없음/있음/비한글 3분할로 고정한다. 1M 사전판에서
`A-D > 0`, `B-D > 0`, `E-D > 0` 중 하나라도 실패하면 이 설계를 즉사한다.
생존할 때만 10M, 3시드, 4배 유지율과 paired bootstrap으로 확장한다.

## 주장 경계

1M 한 시드 사전판은 알고리즘 상한 검사일 뿐 승격 증거가 아니다. GLIM 고유
주장은 true 주소가 빈도대 셔플 주소를 독립 시험구간에서 이길 때만 가능하다.
