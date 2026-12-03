# GLIM3-683 GTQIM 기각

## 결론

**PRE-GPU KILL.**

GTQIM은 GLIM role bits를 vector key feature로 투영한 뒤 generic S4D/interdomain 연산을
수행한다. 따라서 GLIM 비트가 주소·상태·읽기 연산으로 끝까지 보존되는 native body가
아니고, 본질적으로 구조 feature를 넣은 범용 vector model이다.

Transformer는 이후에도 동일예산 상대 대조군으로만 둔다. 발명 후보로는 세지 않는다.
683은 CPU 파라미터/MAC 감사만 했으며 모델 구현·GPU·학습·평가를 전혀 하지 않았다.

다음 후보의 필수조건:

1. 58-bit word가 학습 vector embedding으로 치환되지 않는다.
2. 주소 비교·상태 쓰기·읽기·결합 중 핵심 연산이 bitwise/XNOR/popcount/정수 누산으로 정의된다.
3. learned vector는 최종 joint logit 복원용 제한 경로만 허용하고 native body를 대체하지 않는다.
4. 동일 compute Transformer는 오직 상대 점수판이다.
