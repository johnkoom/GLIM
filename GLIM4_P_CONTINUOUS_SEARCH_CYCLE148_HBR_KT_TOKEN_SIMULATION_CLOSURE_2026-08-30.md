# GLIM4-P 연속탐색 Cycle 148 — HBR-KT token simulation 폐쇄

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-KT`  
판정: `BLOCKED_OFF_GOAL__DEPLOYED_READ_IS_TOKEN_CLASS_LOOKUP__READY_WITHDRAWN`

정정 권위: Cycle150. 아래 HBR-KT 폐쇄는 유지되지만, `token table 모사에 관계 수만큼 추가 상태가
필요하다`는 일반 조건은 철회한다. 고정 알파벳 TOKEN은 고정 `ID -> GLIM code` compiler 뒤에서 같은
online literal 알고리즘을 상수비용으로 정확 실행할 수 있다.

## 이전 턴 진전 판정

Cycle147은 literal-margin confound를 발견하고 exact-matched control로 교정했으므로 실제 진전이다.
그러나 교정된 대조군은 확률법의 공정성만 고쳤고, active GOAL의 `GLIM literal lineage가 P-state에서
소실되지 않아야 한다`는 더 상위 관문을 증명하지 않았다.

## token simulation 반례

HBR-KT의 deployed Read가 참조하는 것은 다음뿐이다.

```text
history: fit-known WORD ID/OOV의 마지막 63 events
model:   z_W(w), CONTEXT counts e_ab/e_a/e_b, word degree k_w, trie cache
read:    a_w -> c_b -> omega_a -> q(w|h)
```

FORM graph, signed GLIM literal, `z_L`, FORM count는 fit 뒤 `q(w|h)`의 인자가 아니다. 유한 known-word
집합 `V`에 대해 token model `T`가 `w -> z_W(w)`, `k_w`, CONTEXT counts와 같은 trie를 그대로 저장하면

```text
for every known-word history h and candidate w:
  q_T(w|h) = q_HBR-KT(w|h)
```

이다. `T`는 canonical GLIM FORM을 읽을 필요가 없다. GLIM-C legal projection은 두 모델에 공통으로
붙일 수 있으므로 HBR-P의 nonlocal context gain까지 GLIM 고유가 되지는 않는다.

## 왜 matched TRUE 승리만으로 부족한가

TRUE FORM이 fit partition을 더 좋게 만들 가능성은 남는다. 그러나 그것은 **training-time structural
regularizer**의 소유권이다. 현재 GOAL과 `무벡터 기준`은 각 choice literal이 내부의 명시적
literal/gate/operator로 남아 P-state의 Write 또는 Read를 직접 바꾸도록 요구한다.

HBR-KT는 배포 시 compiled `z_W`만 남기므로 다음 문장은 틀리다.

```text
HBR-KT가 GLIM bit 흐름을 online relation state의 직접 주소·query로 읽는다.
```

맞는 문장은 다음뿐이다.

```text
GLIM FORM이 offline word-class partition의 prior로 사용됐다.
```

이는 active GOAL의 `일반 벡터 임베딩의 전처리 장식으로 소실되지 않음`을 이산 cluster로 바꿔 반복한
것이다. dense vector가 아니라는 자료형 차이는 면책이 아니다.

## 가능한 세 수리와 환원

### A. known word마다 FORM score를 online Read에 다시 곱함

고정 vocab에서는 그 score를 word별 scalar/table로 미리 계산할 수 있어 Cycle116의 fixed-code simulation과
동형이다. 계산만 늘고 새 상태 불변량은 없다.

### B. OOV word의 GLIM FORM으로 block을 만들어 이후 context에 Write

raw literal lineage는 생기지만 Cycle53의 open-world relation cold-start 경로다. 648/667은 OOV 입력 prior만
검증했고 relation-state 확장은 직접증거와 적용질량 상한에서 닫혔다. 같은 가설을 HBR 이름으로 재실험하지
않는다.

### C. 모든 known word block을 FORM만으로 매번 재추론

말뭉치 동적 관계를 버리고 spelling/form에서 semantic class를 정하는 F1 static-form 계열로 환원된다.
GLIM30과 정적 Hamming/tensor/field 대조가 이미 닫았다.

따라서 HBR-KT 내부의 작은 수정으로 active GOAL을 복구하는 길은 없다.

## 여섯 메커니즘 재판정

| 항목 | 재판정 |
|---|---|
| State | bounded tail은 있으나 내용은 WORD-ID이며 literal lineage 없음 |
| Write | known WORD-ID count append; GLIM literal이 relation address/value를 만들지 않음 |
| Compose | whitespace-aligned word-event monoid는 exact |
| Read | normalized selective class Read지만 token model이 exact 모사 |
| Credit | KT/CRP relation credit는 존재하나 GLIM literal의 online write/read credit 아님 |
| LegalOutput | GLIM-C로 exact; generic P 이득의 소유권을 바꾸지는 않음 |

정규화·Compose·control이 맞아도 근본 구조 관문이 비었다. 따라서 algebra toy가 PASS해도 active GOAL의
핵심 주장은 달라지지 않는다.

## 다음에 필요한 비동형 조건

새 후보는 최소한 다음을 만족해야 한다.

```text
두 histories가 token 이름의 전단사 치환 아래 같은 equality/frequency 패턴을 가져도,
canonical GLIM literal 관계의 서로 다른 partial execution 때문에
Write address 또는 Read query가 달라지고,
그 차이를 canonical compiler를 모르는 matched TOKEN/SHUFFLE이
같은 모델·표본·MDL 예산에서 학습하기 더 어려워야 한다.
```

고정 유한 vocab에서는 token model이 고정 compiler를 앞에 붙여 어떤 결정적 GLIM 계산도 상수비용으로
논리적 모사할 수 있다. 따라서 필요한 비동형성은 계산계급이나 relation-state 크기가 아니라 제한된 학습
계약에서의 회로 MDL·표본효율 분리다. 동시에 TRUE가 exact-matched SHUFFLE/TOKEN보다 자연 nonlocal
loss와 total description length에서 이겨야 한다. OOV-only prior, static form similarity, runtime에 쓰이지
않는 offline regularizer는 이 조건을 못 채운다.

## 실행 판정

```text
HBR_KT_ALGEBRA_TOY_READY = WITHDRAWN
CODE = NOT_WRITTEN
RUN = NOT_RUN
GPU = NOT_RUN
DOCKER = NOT_RUN
NEXT = NEW_EVIDENCE_AUDIT_ONLY
```

Cycle144의 과거 승인 문구는 더 이상 유효하지 않다. HBR-KT code/run은 승인 대기 상태가 아니라
구조적으로 폐쇄된 상태다.
