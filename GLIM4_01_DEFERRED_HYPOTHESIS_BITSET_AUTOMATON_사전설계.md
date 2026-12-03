# GLIM4-01 지연선택 가설비트셋 오토마톤 사전설계

작성일: 2026-08-26  
약칭: `DHBA`  
상태: `THEORY_PASS__ONE_COMPRESSION_AUDIT_AUTHORIZED`

## 실패사에서 나온 단일 가설

CELC는 과거를 정확히 운반했지만 쓸 과거를 고르지 못했다. 51/102/155 계열도
`지금 하나를 써 두고 나중에 읽는` 순서에서 write/read 중 하나가 무너졌다.

DHBA는 사건 하나를 쓰지 않는다. 가능한 GLIM 시간규칙의 **부분실행을 모두 켜 두고**,
뒤에 들어오는 GLIM 비트가 맞지 않는 실행만 지운다. 선택은 write gate나 query gate가
아니라 미래 증거와의 exact 경로일치가 수행한다.

## 고정 상태와 전이

노드 수 `K=4096`인 희소 NFA를 고정한다. 각 노드는 GLIM 실행어의 정확한 구간·위상과
규칙 안의 역할을 갖는다. 실행상태 `H_t`는 활성 노드의 packed bitset 하나다.

```text
H_t = START[g_t,b_t] OR POST[g_t,b_t](H_(t-1))
```

- `g_t`: 합법 GLIM prefix parser의 현재 위상.
- `b_t`: 실제 다음 GLIM bit.
- `START`: 현재 `(g,b)`에서 새로 시작하는 규칙노드 bit mask.
- `POST`: 현재 `(g,b)`와 맞는 희소 edge만 전진시키고, wildcard self-loop는 유지한다.
- 규칙은 2~4개의 phase-tagged bit literal과 그 사이의 wildcard loop로만 구성한다.
- 문장경계 reset 여부도 규칙에 봉인된 하나의 literal이며 사후 조정하지 않는다.

각 예측노드는 한 grammar phase에서 `-1/+1` 정수표를 낸다. 활성표의 합 `q`를 독립
calibration split의 정수 `zero/one` 횟수로 확률화한다. 합법 trie에서 한 갈래만 가능하면
그 비트 확률은 정확히 1이며, 두 갈래면 이 확률을 쓴다. 따라서 완성 글자 확률은
prefix-free 합법 GLIM 언어에서 정확히 정규화된다.

## 정확 불변량

초기 `H_0=0`에서 매 비트 뒤 `H_t`는 다음 집합과 정확히 같다.

```text
입력 prefix b_1...b_t를 읽고 도달 가능한 모든 DHBA 규칙노드의 집합
```

귀납 단계에서 `START`는 길이 1의 새 실행 전부를 넣고, `POST`는 이전 도달집합의 합법
후속만 합집합하므로 누락과 가짜노드가 없다. scalar NFA와 packed 실행의 bit mismatch가
한 건이라도 나오면 구현은 즉시 실패다.

wildcard self-loop는 감쇠가 없으므로 규칙의 두 literal 사이 거리는 임의 길이다. 다만
보존하는 것은 원문 전체가 아니라 고정된 `K`개 규칙의 부분실행 여부다. 이 경계는 숨기지
않는다.

## 기존 계보와 다른 지점

- CELC/102/155: 한 payload를 먼저 고르지 않는다.
- 214/219/618: 한 deterministic predictive label만 들지 않고 동시 부분실행의 subset을 든다.
- 190 Tsetlin: 고정 시간칸 clause 투표가 아니라 미래 입력으로 정확히 전진·소멸하는 NFA다.
- 47~89 fast weight, ledger, pointer, attention: 사건주소·행·최근창을 저장하거나 검색하지 않는다.
- STE/dense recurrence: gradient, float shadow state, matrix hidden transition이 없다.

NFA 자체는 오래된 계산원리이므로 세계 최초라고 주장하지 않는다. 새 주장은 오직
`canonical GLIM phase literal + deferred subset selection + exact legal-bit output`이 기존
GLIM 실패축의 빈칸인지다.

## 학습법

1. TRUE, 빈도대 SHUFFLE, TOKEN은 같은 codeword/length multiset과 같은 `K`, 규칙길이,
   후보 수, MDL 비용을 쓴다.
2. train에서 grammar-node prior의 next-bit residual에 대해 길이 2부터 시작한다.
3. literal 하나를 붙였을 때의 정수 log-loss 감소가 가장 큰 규칙만 확장한다.
4. calibration에서 `gain_bits > rule_description_bits`인 규칙만 채택한다.
5. 채택·탈락 뒤 다시 보지 않으며 `K=4096`을 넘기지 않는다.
6. test bit, test target, 외부 모델·가중치·embedding·teacher는 학습에 쓰지 않는다.

학습 중 후보별 횟수를 세는 임시 통계는 허용하지만, 봉인 모델에는 규칙그래프와 정수
calibration count만 남는다. 코퍼스가 커져도 runtime 상태와 모델 상한은 변하지 않는다.

## 한 번의 감사 계약

이 판 하나에서 synthetic invariant와 자연 압축성을 함께 본다. 실패하면 규칙 수·길이·
reset·threshold를 바꾼 후속판을 만들지 않고 전체 실패사로 돌아간다.

- 자료: 기존 frozen corpus cache의 서로 겹치지 않는 train/cal/test.
- 비교: grammar prior, 기존 order64 bitflow, 같은 규칙의 persistence 파괴, TRUE/SHUFFLE/TOKEN.
- exact gate: scalar/packed 활성집합·vote·확률 mismatch `0`, finite, legal mass error `<=1e-9`.
- 고정성 gate: runtime state `4096 bit + finite grammar state`; event row/pointer/window `0`.
- 품질 gate: order64 대비 열세 `<=0.10 BPC`.
- 소유 gate: TRUE가 SHUFFLE과 TOKEN을 각각 `>=0.10 BPC`, block CI95 하한 `>0`.
- 지연선택 gate: persistence 파괴 대조보다 `>=0.05 BPC`, CI95 하한 `>0`.
- 압축 gate: 봉인 규칙모델 `<=8 MiB`이고 order64 sparse checkpoint보다 `>=100x` 작다.

713의 기존 자연판은 TRUE가 TOKEN/SHUFFLE보다 `+0.16418/+0.14560 BPC`였다. DHBA가
그 작은 쪽의 `68.7%` 이상을 고정 규칙으로 보존해야 `+0.10` 문을 통과한다. 이것은 성공
주장이 아니라 이번 단 한 판을 허가하는 정량 반증선이다.

## 즉시 KILL 조건

1. 활성집합이 규칙 수나 문장 길이에 따라 추가 메모리를 만든다.
2. scalar/packed exact invariant가 한 번이라도 다르다.
3. persistence 파괴가 같거나 더 좋다.
4. TRUE-control 작은 격차가 `0.10 BPC` 미만이다.
5. order64 격차 또는 100배 압축문 중 하나라도 실패한다.

## 근거

- `GLIM4_01_CANONICAL_EVENT_LATCH_CIRCUIT_종합판정.md`
- `GLIM4_01_FIXED_STATE_WRITE_READ_CREDIT_NO_GO_2026-08-26.md`
- `GLIM4_01_BITFLOW_RULE_LEARNING_판정.md`
- `GLIM3_713_GVES_1M_AUDIT.json`
- `GLIM3_190_시간주소_유한논리절_후보선택_결과판정.md` (`git 0446671^`)
- `GLIM4_01_EXECUTABLE_GRAMMAR_MODEL_LOCAL.py`
