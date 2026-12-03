# GLIM4 GRB 단일실험 계약

작성일: 2026-08-26  
후보: `GRB = GLIM Rule Brain`  
상태: `PREREGISTERED_BEFORE_NATURAL_VALIDATION`

## 근본 문제

LCC 100M TRUE는 살아 있는 order64 문맥만 남겨도 `41,313,682`개 행과
`504,176,539 bytes`가 필요하다. 각 행은 특정 64-bit 문맥의 zero/one 횟수이므로
학습량과 함께 증가하는 episodic ledger다. Transformer의 weight처럼 여러 문맥이 같은
예측법을 공유하지 않는다.

동시에 기존 GLIM4 C5X는 문자경계에 정렬된 최근 8개 GLIM 실행어의 bit/valid 관계를
grammar node별 Boolean tree로 학습했고, TRUE가 SHUFFLE보다 우수했지만 단독 절대 BPC는
order64보다 크게 나빴다. 따라서 규칙만으로 몸통을 교체하는 길은 닫혔지만, 규칙을 약한
문맥의 공용 prior로 쓰고 강한 불규칙 문맥만 예외장부에 남기는 결합은 시험되지 않았다.

## 단일 가설

```text
count=2인 order64 행은 두 관측만 기억한 약한 episodic state다.
이를 삭제하고, 그 자리를 GLIM 경계정렬 Boolean rule의 공용 residual로 대체하면
LCC보다 훨씬 작은 저장량에서 거의 같은 BPC를 유지한다.
canonical TRUE의 rule gain은 길이·빈도대 SHUFFLE보다 커야 한다.
```

## 고정 알고리즘

1. TRUE/SHUFFLE 각각 첫 1M train 문자에서 기존 C5X 규칙뇌를 한 번 학습한다.
2. calibration은 바로 다음 25K train 문자만 쓴다. 자연 validation은 학습·선택에 쓰지 않는다.
3. 기존 100M LCC에서 `zero+one==2` 행만 제거한다. `>=3` 행의 key/count는 exact 보존한다.
4. retained exact key가 있으면 기존 LCC 확률을 그대로 사용한다.
5. key miss에서는 기존 order20 logit에 C5X의 문맥 residual logit만 더한다.
6. C5X node prior 자체는 더하지 않는다. 규칙 증거가 없으면 residual은 정확히 0이라
   기존 order20 fallback과 같다.
7. legal GLIM grammar projection은 변경하지 않는다.

이는 C5X 단독 재시험도, count threshold만 올리는 pruning도 아니다. 강한 LCC 예외기억과
공유 Boolean rule을 역할 분리한 `rule brain + exception ledger`다.

## 대조

- `FULL`: 봉인 100M LCC 원본
- `PRUNE`: 같은 count=2 삭제, 기존 order20 fallback만 사용
- `GRB`: 같은 count=2 삭제, order20 + GLIM rule residual 사용
- TRUE와 길이·빈도대 SHUFFLE에 동일 학습량·규칙수·삭제조건·시험지를 적용한다.

## 실행 전 exact gate

- rule model serialize/strict-load query 최대오차 `<=1e-12`
- C5X grammar node와 LCC legal trie node가 bit-identical
- retained key/count/overflow decode exact
- 제거 행이 정확히 total=2
- rule evidence가 없는 node의 residual 정확히 0
- checkpoint code/length가 해당 arm의 봉인 LCC와 exact match

한 항목이라도 실패하면 natural validation을 읽지 않는다.

## 단 한 번의 자연 판정

봉인 LCC와 같은 fresh validation tail 마지막 200K, 같은 1,024 위치를 한 번만 쓴다.

승격문:

1. TRUE GRB checkpoint bytes `<=0.82 * TRUE FULL bytes`
2. TRUE GRB의 FULL 대비 열화 `<=0.010 BPC`
3. TRUE에서 `PRUNE-GRB >=0.005 BPC`, paired CI95 하한 `>0`
4. `(PRUNE-GRB)_TRUE - (PRUNE-GRB)_SHUFFLE >=0.005 BPC`, paired CI95 하한 `>0`
5. normalization error `<=1e-9`, target outside `0`, finite

실패 뒤 count threshold, tree depth, 규칙 weight, rule train size를 바꾸지 않는다.

## 주장 경계

통과해도 Transformer 우위나 새 의미정보를 주장하지 않는다. 증명 범위는 canonical GLIM
Boolean 규칙이 약한 episodic rows를 matched SHUFFLE보다 더 잘 대체해 동일품질 저장량을
줄이는지다. 결정트리·factored LM 자체는 기존 기술이며, GLIM 소유권은 matched-control의
저장/품질 분리로만 인정한다.

