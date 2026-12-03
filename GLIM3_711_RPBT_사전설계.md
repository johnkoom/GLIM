# GLIM3-711 RPBT 사전설계

이름: **Recursive Predictive Bit Trie**.

710까지의 product 주소는 세 축이 서로 독립인 척했지만 실제 언어상태는 강하게
상관됐다. 711은 독립축을 버리고, 앞 비트가 연 부분공간 안에서만 다음 비트가 의미를
갖는 조건부 주소를 쓴다.

## 구조

induction 6M의 top 8,192 직전-4글자 사건을 bigram 대비 next-distribution residual로
표현한다. 가장 큰 weighted residual distortion을 가진 노드를 2-means로 둘로 가르는
과정을 128 leaves까지 반복한다.
2-means가 완전동률 residual 때문에 빈 자식을 만들면 train 빈도·문맥순 결정적 반분만
허용하고 그 횟수를 감사한다.

- 각 0/1 분기는 실제 예측질문이다.
- root부터 현재 leaf까지의 bit path가 full 사건주소다.
- root가 아닌 모든 prefix node는 자기 하위 사건의 남은 log-probability 오류만 고친다.
- 128-leaf full binary tree의 correction rows는 정확히 254개다.

fit 4M에서 경로 prefix를 순서대로 읽어 확률을 교정하고, validation에서는 tree와
장부를 고치지 않는다. lookup용 context ID는 외부 표찰일 뿐이고 계산은 path bit와
prefix 장부가 직접 수행한다.

## 대조

- `RPBT254`: 128 leaves, 254 prefix correction rows.
- `SHUFFLE/TOKEN`: tree path multiset·leaf occupancy·row budget을 보존한 문맥 재배치.
- `FLAT256`: 같은 residual signature의 256 단일상태, 256 rows.
- `FLAT768`: 710의 고용량 ceiling.
- `EXACT_BIGRAM`, `EXACT_TOP_CONTEXT`: 공통 바닥과 8,192-row 상한.

## 구현문

```text
EXACT_BIGRAM - RPBT254 >= 0.20 BPC
min(SHUFFLE,TOKEN,FLAT256) - RPBT254 >= 0.05 BPC
RPBT254 - FLAT768 <= 0.03 BPC
RPBT254 - EXACT_TOP_CONTEXT <= 0.05 BPC
nonroot rows = 254, average path <= 10
coverage >= 0.25, finite/normalization/split/provenance/path audit PASS
```

통과하면 3배 적은 상태장부로 768-flat 품질을 보존하는 GLIM bit-prefix 몸통이다. 그때만
GPU 온라인 birth/split/merge 구현과 동일시간 Transformer 비교를 연다. 실패하면
leaf 수, split 기준, depth, smoothing을 조정하지 않고 predictive bit-trie 계열을 닫는다.
외부 pretrained model·weight·embedding·teacher는 없다.
