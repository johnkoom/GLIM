# GLIM4-P 연속탐색 Cycle 238 — OLIFANT memory-based LM 성공원인 환원

작성일: 2026-08-30  
판정: `EXTERNAL_A_PATH_VALIDATION__CPU_TRIE_MEMORY_SCALES_BUT_ROUTE_IS_EXACT_TOKEN_OVERLAP_NOT_GLIM_OWNED`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
CPU_EXPERIMENT = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 새 외부 양성

OLIFANT는 neural embedding 없이 모든 training instance를 prefix trie에 저장하고, 최근 4개 token을
position feature로 써 next token을 예측한다. 세 Read는 다음이다.

```text
IB1-IG: information-gain weighted overlap kNN
TRIBL2: exact tree descent 후 miss 지점부터 kNN
IGTree: single tree path, parent majority와 같은 subtree를 삭제
```

논문은 100M token에서 TRIBL2 `118 token/s`, IGTree `739 token/s`를 CPU에서 보고했고, IGTree의
lossy node pruning은 full instance trie 대비 보통 약 95% 압축이라고 보고했다. 동시에 가장 큰
pretrained model은 실행에 약 256GB RAM이 필요하며, GPT 접근/추월은 trillion-token 회귀 외삽이지
동일 규모 실측 승리가 아니다.

1차 문헌:

- https://arxiv.org/abs/2510.22317

## GLIM 환원

OLIFANT의 성공원인은 다음이다.

```text
route  = 최근 token position의 exact equality 우선
ledger = 모든 observed context와 next-token distribution
lossy  = parent majority를 바꾸지 않는 subtree 삭제
```

이는 A 방향이 공학적으로 말이 된다는 독립 증거다. 하지만 full GLIM code equality로 옮기면 token
ID와 전단사이고, proper-part mismatch를 거리로 쓰면 GLIM3-616/Hamming memory와 Cycle75·208,
component quotient backoff면 AREM-T/GACTM, decision-tree pruning이면 FPE/BDD/CTW 계열이다.

실제 local 증거도 같은 경계를 준다.

- exact memory/AREM log combine은 강했으나 generic token memory였다.
- AREM 종성 quotient는 TRUE와 SHUFFLE 차이 `0.00000 BPC`였다.
- GACTM TRUE는 canonical signal이 있었지만 token bigram보다 `0.681623 BPC` 나빴다.
- SDTL/RPPER는 같은 A 장부를 100M `78.16MB`, p95 `6.533us`로 더 작게 배포했다.

## 여섯 메커니즘

```text
State:       position-ordered context trie + label counts
Write:       exact context-token path append/count
Compose:     trie/count union + boundary examples
Read:        exact descent, weighted overlap kNN 또는 parent distribution
Credit:      next-token accuracy/NLL + trie bytes
LegalOutput: 원 논문은 token output; GLIM-C 부착 가능
```

## 판정

```text
맞음:
  큰 명시 장부 + 작은 CPU retrieval learner는 실용적 LM 경로가 될 수 있다.
  GLIM4-A/SDTL-RPPER-FCEL 방향의 외부 타당성이 강화됐다.

틀림:
  OLIFANT가 nonlocal semantic relation 또는 instance query route를 발명한다.
  token overlap kNN을 GLIM bit로 재부호화하면 GLIM 고유 알고리즘이 된다.
  trillion-token 외삽을 Transformer 실측 승리로 계산한다.

미확인:
  GLIM proper-part가 exact token miss에서 matched TOKEN보다 좋은 discrete route evidence를 제공하는가.
```

OLIFANT식 context width·k·feature weight·IGTree pruning 실험은 열지 않는다. 이는 새 learner가 아니라
A 장부 방향의 독립 공학 근거다. 다음 탐색은 exact equality가 아닌데도 **source/query 양쪽에서 같은
discrete route를 계산하는 자연 구조**만 계속 받는다.
