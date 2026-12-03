# GLIM4-P/RPC 완성형 목표 구조

날짜: 2026-08-31  
상태: `READY_FOR_APPROVAL__NATURAL_1M_CODE_AND_CPU_ONLY`

## 1. 판정 원칙

단발 실험의 한 문턱은 후보 전체의 사망 판정이 아니라 해당 부품과 축에 대한 국소 증거다.

- 품질, 저장량, 속도, 메모리, 합법성, 합성성, GLIM 소유권을 서로 분리한다.
- 자원 gate 실패는 그 구현의 공학 실패이며 수학·예측 원리의 실패로 확대하지 않는다.
- 한 규모의 절편은 스케일 기울기가 아니다. 기울기는 최소 3개 규모에서 판정한다.
- 전체 계열은 핵심 필요조건이 구조적으로 반증됐을 때만 닫는다.
- 양성 결과는 전체 시스템의 부품 증거로 보존하고, 완성 루프에서 한 부품씩 교체해 귀속한다.

## 2. 최종 시스템

`GLIM4-P/RPC`는 두 층이다.

```text
GLIM-C
  canonical 한글 character program
  -> word program trie와 합법 경계
  -> exact Compose와 legal character execution

GLIM-P
  corpus word/context/successor counts
  -> exact relation rows와 bounded context pointers
  -> query-selected conditional distribution
  -> known-word mass + ESC character fallback
```

의미 증거는 말뭉치 관계빈도가 만들고, GLIM은 그 증거의 가역 주소·부분경로 공유·합성·조회·합법 출력을 맡는다.
이 시스템은 corpus-growing 외장장부이며 고정크기 뇌나 의미벡터라고 부르지 않는다.

## 3. 여섯 메커니즘

### State

- canonical GLIM word-program trie와 terminal rank
- unigram과 distance-1·2 exact sparse relation rows
- unigram 대비 sparse log-odds conjunction Read
- optional exact joint2 row, d2 scalar mixture와 whole-word contextual pointer
- train-only scalar expert weights
- GLIM4-01 order20/64 character fallback
- frozen 배포용 exact address/value compiler

### Write(address, value)

완전한 source/context word program을 주소로, 완전한 successor word program과 관측 횟수를 값으로 쓴다.
초성·중성·종성의 모양에서 의미 edge를 만들지 않는다.

### Compose

같은 exact key의 정수 count를 더하고, 구간 경계의 유한 word tail/head만 한 번 재생한다.

```text
Decode(Compose(State(A), State(B))) = Decode(State(A ++ B))
```

물리 codec은 freeze 뒤 다시 만들 수 있지만 논리 relation graph는 변하지 않아야 한다.

### Read(query, state)

직전 word의 d1 row와 두 칸 전 word의 d2 row를 unigram 대비 sparse log-odds로 결합하고, explicit target
합집합과 background 상수만으로 exact 정규화한다. exact joint2 row와 104F/I pointer는 1M에서 sparse하거나
음성이므로 baseline에서 빼고 full loop 뒤 optional 부품으로만 둔다. 첫글자 다수결, Hamming 의미거리,
hidden-vector feedback은 쓰지 않는다.

이 log-linear 결합과 sparse exact normalization은 새 수학이 아니라 Heafield et al. (ACL 2016)의 backoff LM
정확 정규화 원리에 포함된다. lexicographic prefix interval 누적합으로 word 확률을 character 확률로 내리는
방법도 Roark & Gutkin (SLPAT 2022)에 이미 있다. GLIM 연구대상은 이 알려진 부품을 문자 내부 C/J/T bit
경로와 raw-character legal execution에 붙였을 때의 효과이며, 그 조립의 신규성과 성능은 아직 미확인이다.

whole-word/character/OOV mixture도 Cotterell et al. 및 Matthews et al. (NAACL 2018)의 open-vocabulary LM
계열에 속한다. 따라서 이 전체 구조는 새 핵심엔진이 아니라, 사용자 승인 장부 tradeoff를 정확히 재는
비벡터 통합 기준선이다.

### Credit

관측 successor의 정수 conditional log likelihood로 count와 소수의 scalar expert weight만 갱신한다.
다음 정답을 본 gate나 외부 teacher는 쓰지 않는다.

### LegalOutput

known-word categorical mass와 ESC mass를 합 1로 정규화한다. 선택한 word는 canonical GLIM character program으로
강제 실행하고, ESC는 GLIM4-01 character predictor로 들어간다. 모든 출력은 합법 GLIM 문자 공동분포로 환산한다.

## 4. 과거 양성 부품의 자리

| 부품 | 채택할 양성 | 남겨 둘 한계 |
|---|---|---|
| GLIM4-01 | 직접 bitflow, 다점 품질 상승, legal output | 장부와 투영비용, 장거리 의미 부족 |
| LCC | 죽은 row exact 제거와 예산 재투자 | 일반 compiler 이득 |
| SDTL/RPPER | 100M exact 장부 78.16MB, p95 6.53us | 관계 selector와 품질은 만들지 않음 |
| RFL | Compose/decode/legal 통과, 점수화된 관계사건의 raw-char 환산 `+0.210332 BPC` | 완전 raw-text BPC 아님, OOV 철자·첫 단어·비단어 문자 미점수, 1M TRUE가 TOKEN보다 5.16% 큼 |
| 104F/I | whole-word candidate recall과 bounded exact pointer | 1M likelihood는 unigram 혼합보다 `0.00649 BPC` 나빠 baseline 제외 |
| QOR-O | joint output을 보존한 작은 GLIM 형태 잔차 | 선택적 보조부품, 핵심 예측기관 아님 |

RWKV, xLSTM, Muon, GBSR, KPS, TAPES의 양성은 비교용 일반 원리로 보존하지만 비벡터 RPC 본체에는 넣지 않는다.

## 5. RFL 단발 판정의 수정

RFL 1M의 올바른 판정은 다음이다.

```text
관계사건 d1+unigram 개선: PASS (`+0.081087 BPC`, word-event 범위)
104F/I likelihood 기여: LOCAL_FAIL (`-0.006486 BPC` vs unigram mixture)
sparse d1+d2 log-odds Read: UNVERIFIED
exact joint two-word context: LOCAL_FAIL_STORAGE_COVERAGE at 1M, optional upper-bound
완전 raw-character 일반예측: UNVERIFIED
GLIM lexicon/prefix locality: PASS vs SHUFFLE
1M total storage ownership: FAIL vs TOKEN
storage scaling: UNVERIFIED
전체 RPC 적합성: PARTIAL_PASS
```

RFL 검증 200,004글자에는 한글 단어 48,981개가 있었지만 실제 점수화된 관계쌍은 31,810개였다.
OOV는 13,497단어(`27.56%`), 52,090글자(`26.04%`)였고 RFL은 OOV 철자열 대신 ESC 사건 하나만
점수화했다. 따라서 `+0.210332`는 exact-only 대비 혼합의 국소 차이로는 유효하지만, 후속 원인분리에서
unigram 혼합이 transfer 혼합보다 `0.006486 BPC` 더 좋았다. 이를 pointer 관계전이 이득이나 GLIM4-01·
Transformer 대비 full raw-text BPC로 쓰면 안 된다.

따라서 동일 RFL codec의 노브를 사후 조정하지 않는다. 대신 완성 RPC에서 RFL의 논리 relation graph와 Read를
고정 부품으로 사용하고, 물리 저장기는 독립 슬롯으로 평가한다.

## 6. GLIM 고유분과 generic 부분

### generic

- corpus relation counts
- adjacency rows와 contextual pointer
- entropy coding과 graph ordering
- scalar mixture와 exact probability table

### GLIM 고유 후보

- embedding 없이 canonical character/word program을 직접 key로 사용
- 한글 word-program trie의 C/J/T 내부 실행과 legal path
- chunk Compose 뒤에도 유지되는 character/word 경계와 legal execution
- known word와 ESC/OOV를 같은 합법 GLIM 출력으로 연결
- matched TOKEN_LEX/ARBITRARY_BINARY/JAMO보다 좋은 total-cost 또는 OOV fallback slope

같은 exact word 분포를 어느 가역 prefix tree로 내려도 known-word likelihood는 동일하다. 따라서 current RPC에서
GLIM 고유 known-word 품질이득은 `0`으로 예측되며, relation 품질은 corpus count/Read의 generic 성과다.
마지막 항목이 다점 실험에서 없으면 RPC는 좋은 비벡터 관계장부지만 GLIM 고유 우위는 미확인이다.

## 7. 완성 우선 검증 순서

### A. 논리 완성

먼저 한 규모에서 `Write -> Compose -> Read -> LegalOutput` 전 경로와 raw-text likelihood를 완성한다.
이 단계에서 한 비용 문턱을 놓쳐도 전체 후보를 죽이지 않고 실패한 슬롯만 기록한다.

### B. 다점 스케일

알고리즘과 codec을 고정한 채 `1M -> 10M -> 50M -> 100M`을 측정한다.

- heldout raw-character BPC와 prequential regret
- relation coverage와 rare/OOV BPC
- key/index/payload/metadata/checkpoint/working-set 총 bytes
- build time, warm read p50/p95, end-to-end generation latency
- trainable parameter와 외장장부를 분리한 총비용

### C. matched 귀속

각 규모에서 TRUE/TOKEN_LEX/ARBITRARY_BINARY/JAMO/COMMUNITY와 동일 relation evidence를 유지한다.
GLIM 소유권은 단일 숫자 승리가 아니라 다음 중 하나의 다점 추세로 판정한다.

1. 같은 품질에서 total-cost slope가 더 좋다.
2. 같은 총예산의 근사·pruning 조건에서 BPC/regret slope가 더 좋다.
3. matched JAMO/TOKEN fallback보다 legal OOV/부분조립 품질 이득이 재현된다.

canonical word-program order의 prefix interval을 relation row의 exact range-read에 직접 사용하는 계약은
`GLIM4_P_RPC_PREFIX_INTERVAL_READ_AUDIT_2026-08-31.md`를 따른다. TOKEN 대조에는 기존 빈도순뿐 아니라
Unicode lexical order와 임의 binary tree도 포함해 일반 prefix 실행의 이득을 분리한다. known-word
likelihood의 표현 불변성은 `GLIM4_P_RPC_REPRESENTATION_INVARIANCE_AND_OWNERSHIP_AUDIT_2026-08-31.md`를 따른다.

### D. Transformer 비교

RPC 자체가 완성된 뒤 동일 corpus와 장비에서 1M·10M·50M·100M Transformer의 품질, 학습·추론시간,
총메모리와 전력을 비교한다. TOKEN 장부 대조를 Transformer 대조로 대신하지 않는다.

## 8. 전체 실패 조건

다음 중 하나가 다점·matched 증거로 구조적으로 확인될 때만 전체 계열을 닫는다.

- relation Read가 exact-row-only보다 일관되게 예측정보를 추가하지 못한다.
- Compose가 경계 크기를 제한하면서 exact relation을 보존할 수 없다.
- legal word/ESC 결합이 확률질량과 raw-text likelihood를 동시에 보존할 수 없다.
- 고정 알고리즘의 최소 3개 규모에서 GLIM 고유 total-cost·품질·OOV 이득이 모두 0 또는 음수다.
- 동일 품질의 총비용이 scale과 함께 Transformer보다 구조적으로 더 빠르게 악화한다.

그 전까지는 `PARTIAL_PASS`, `LOCAL_FAIL`, `UNVERIFIED`로만 기록한다.

## 9. 현재 판정

```text
판정: READY_FOR_APPROVAL__NATURAL_1M_CODE_AND_CPU_ONLY
합성 adapter toy: CPU 1회, 20/20 gate PASS
자연 corpus·checkpoint·GPU 실행: 0회
다음 작업: 정확한 사전등록에 대한 별도 코드·CPU 승인
```
