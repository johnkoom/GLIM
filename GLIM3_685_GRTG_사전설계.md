# GLIM3 685 — GRTG 사전설계

## 발명

`GRTG = GLIM Relational Transduction Generator`.

최근 문맥의 글자를 단순 복사하지 않고, GLIM의 합법 초·중·종 조립 연산을 적용해
다음 글자 후보를 만든다. 문맥 위치 `d`의 글몸을 `phi(x[t-d])`, 합법 변환을 `T_o`라 하면

```text
route r = (d, o)
y(r) = decode(T_o(phi(x[t-d])))
p_rel(y|h) = sum_{r:y(r)=y} p(r|h)
```

이다. 학습 때 정답 donor 하나를 고르지 않고 정답으로 귀착되는 모든 잠재 route의 확률을
정확히 합산한다. 추론 때도 모든 route를 joint token 행으로 scatter-add하므로 gold route나
후보 제한 누출이 없다. 일반 joint LM 분포와 target-free gate로 혼합한다.

첫 연산집은 최근 64글자에 대한 exact copy와 초·중·종 중 정확히 한 성분 교체다. 이 연산집은
384P가 증명한 합법 운반자를 쓰되, 당시 비어 있던 selector를 causal route distribution으로
정의한다. 385~405의 동결 상태 재점수·대여자 휴리스틱과 달리 `(lag, operator)` 전체가
학습되는 확률변수이며 최종 음절확률은 route marginal로 정확히 정규화된다.

## 실행 전 질량 감사

모델을 만들기 전에 50M cache의 2M heldout 전체에서 다음을 센다.

- TOKEN: 정답 글자가 최근 64자에 그대로 존재하는 exact-copy reach.
- TRUE: exact-copy는 없지만 최근 글자의 초·중·종 한 성분 교체로 정답을 만들 수 있는 추가 reach.
- SHUFFLE: 한글 여부와 train 빈도대를 보존해 글몸을 재배치한 동일 추가 reach.

TRUE 추가 위치를 완벽 예측한다는 비현실적 상한조차 full BPC `+0.15`를 살 수 없으면 즉시
종료한다. 통과해도 성능 증거가 아니라 causal selector 감사로 갈 자격만 얻는다.

## 후속 대조 계약

- BASE: 공유 LM 몸통.
- COPY: 동일 lag head의 token exact-copy pointer.
- TRUE: COPY + 실제 GLIM 한 성분 변환 route.
- SHUFFLE: TRUE와 같은 route 수·파라미터·연산량, 빈도대 보존 글몸 재배치.
- RANDOM-OP: 합법 출력 멀티셋은 같고 C/J/T 의미만 제거한 연산자 배치.

step-0 mixture gate는 0이며 BASE logits와 bit-exact해야 한다. 단일 시드에서
`BASE-TRUE >= 0.15 BPC`와 `min(COPY,SHUFFLE,RANDOM-OP)-TRUE >= 0.03`을 동시에 못 넘으면
인접 lag·operator·gate 튜닝 없이 종료한다.

## 주장 경계

이 문서는 새 관계 생성 몸통의 사전등록이다. oracle reach는 학습 가능성, 실제 BPC,
Transformer 우위 또는 의미 이해를 증명하지 않는다.
