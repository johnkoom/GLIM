# GLIM4-02 GAST 자연 적용량 실패 후 근본 재감사

작성일: 2026-08-27  
판정: `KILL_GAST_NATURAL_FAMILY__REJECT_GLYPH_BITS_AS_SEMANTIC_CONTROL_FLOW`

## 봉인 결과

- local character bigram: `4.897612 BPC`.
- TRUE GAST gain: `-0.000016 BPC` — 오히려 악화.
- TRUE 적용질량: `0.0270%`, 유효예측 exact `1.1111%`.
- TRUE-control 소유마진: `+0.000061 BPC`.
- SHUFFLE/TOKEN gain도 `-0.000077/-0.000109 BPC`.
- TRUE program은 합성의 조립연산을 버리고 `TOP` 복사만 골랐다.
- evaluation 200만 전이에서 TRUE는 underflow `207,905`, max depth `5`였다.

결과 SHA256: `66403CB3476F0046E097B5E198D2ECCCFC7C5881E88537AB886308B16F179A22`.

네 성능문은 전부 큰 폭으로 실패했고 구현·split·multiset·정규화 문은 통과했다.

## 근본 원인

### 1. jong/phase bit는 자연 push/pop 괄호가 아니다

합성판은 nonempty-jong과 숨은 두 bit가 control language가 되도록 만들었다. 자연문에서는
같은 clause가 PUSH보다 POP을 먼저 대량 발화해 stack이 비었다. underflow 207,905가 그
직접 증거다. 종성·초중 구조는 글자 조립문법이지 의미관계의 여닫기 표지가 아니다.

### 2. 자연 관계는 character-level LIFO가 아니다

한국어가 head-final이고 후치 단서를 써도, 모든 다음글자 의존성이 한 개 LIFO stack으로
정렬되지는 않는다. 주제 지속, 공기, 담화, lexical 연상은 stack top과 무관하다. GAST의
적용질량 `0.027%`는 구조가 틀린 칸을 정확히 보여 준다.

### 3. raw jamo 조립은 의미변환이 아니다

합성에서는 top 초성 + below 중성이 정답이었다. 자연 induction은 그 operator를 버리고
단순 TOP을 택했고, 그것도 exact `1.11%`였다. 글자 구성요소를 옮기는 연산과 문맥 의미를
계산하는 연산은 다르다.

### 4. 프로그램 탐색을 키우면 해결이 아니라 다른 계열이 된다

clause 수, operator, guard, stack 종류를 늘리면 latent grammar/program induction으로 가며
후보수가 폭발한다. corpus suffix를 외워 복구하면 장부·parser가 되고, 작은 규칙을 유지하면
이번처럼 적용량이 없다. 봉인 조건대로 튜닝하지 않는다.

## 세 번 이상 반복된 기본가설 반증

1. PCBR: postfix를 semantic address로 가정했으나 cell 80.69% 붕괴, full gain `-0.000105`.
2. GAST: GLIM phase를 push/pop control로 가정했으나 mass `0.027%`, gain `-0.000016`.
3. 이전 morphology/seam/connection 계열도 구조신호는 있었지만 큰 자연 의미이득이 없었다.

따라서 다음 기본가설은 폐기한다.

```text
초중종 비트의 표면규칙만으로 자연 의미의 주소·query·control flow가 직접 태어난다.
```

## 유지되는 기본가설

```text
GLIM은 의미표찰이 아니라 실행 가능한 조립언어다.
GLIM 고유분은 legal execution, unseen composition, primitive sharing, bit hardware 비용이다.
일반 장거리 의미상태는 별도의 sequence 원리이며, 그 원리가 generic이면 성능도 generic이다.
```

닫힌어휘에서 복호 가능한 GLIM frame과 character ID는 같은 정보를 가지므로 이 경계는
취향이 아니라 정보론적 한계다.

## 다음 연구문

GAST의 guard·depth·lambda·operator를 바꾼 자연 재시험은 금지한다. 다음 후보는 glyph bit를
semantic control label로 가정하지 않아야 한다.

새 실험을 열려면 다음 중 하나를 이론식으로 먼저 만들어야 한다.

1. 기존 RNN/SSM/attention/fast-weight/PSR/stack과 update algebra가 다른 일반 predictive
   state 원리.
2. 같은 품질에서 GLIM compiler가 그 일반 원리의 실제 연산·저장·energy를 크게 줄이는
   구성적 증명.
3. closed-vocabulary 의미가 아니라 open-world 조립 사건에서 적용질량을 크게 만드는 새
   학습계약.

그 전 GPU·자연모델·스케일링은 금지한다.

## 산출물

- 계약 SHA256: `4B14CB35991DA6C851559DF680E54AF4C1591B55EB555A5ED44071774D63E31A`
- 코드 SHA256: `CBA210865F0F6B9BF5A81BE12D01729FA23C24C06E94EAFB0ADB701FB0225AF2`
- 결과 SHA256: `66403CB3476F0046E097B5E198D2ECCCFC7C5881E88537AB886308B16F179A22`
- 합성 후 감사 SHA256: `0250CAA64ED099EFB98720BABC2BC412806E9F3AC2F68B908D68FB0462A5C867`
