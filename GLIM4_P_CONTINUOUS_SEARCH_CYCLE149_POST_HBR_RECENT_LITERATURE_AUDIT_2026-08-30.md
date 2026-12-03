# GLIM4-P 연속탐색 Cycle 149 — HBR 이후 최근 문헌 비동형 감사

작성일: 2026-08-30  
판정: `NO_NEW_HYPOTHESIS__RESOURCE_CONDITION_CORRECTED_BY_CYCLE150__ACTIVE_SEARCH_CONTINUES`

정정 권위: Cycle150. 이 문서의 문헌 폐쇄는 유지하지만, unrestricted TOKEN 모사가 relation 수 비례 추가
상태를 요구한다는 조건은 철회한다.

## 현재 결론

Cycle148로 HBR-KT의 deployed Read가 token-class lookup에 정확히 환원됐다. 최근의 byte·finite-state·
associative-memory 계열에서도 GLIM literal이 online Write/Read의 주소와 query를 직접 만드는 새 메커니즘은
찾지 못했다.

## 최근 문헌 환원

### Transducing Language Models

결정적 문자열 변환을 finite-state transducer로 조합해 LM 분포를 다른 단위계로 옮긴다. 모델 파라미터와
의미 상태를 바꾸지 않으므로 GLIM-C의 정확한 실행·출력 인터페이스에는 유용하지만 GLIM-P의 새 기억법은
아니다.

근거: https://arxiv.org/abs/2603.05193

### Byte Latent Transformer

raw byte 입력과 entropy 기반 dynamic patch를 쓰지만 patch 표현 뒤의 일반 예측기관은 dense Transformer다.
문자·byte를 보존하는 효율화 증거이지, GLIM bit가 의미 상태의 인과적 연산자로 남는 증거가 아니다.

근거: https://aclanthology.org/2025.acl-long.453/

### 나머지 최근 후보군

discrete controller는 Transformer 본체와 분리되지 않았고, phase/associative memory는 matrix state와 outer
product에 의존하며, token associative memory는 명시적 token 장부로 환원됐다. 현재 봉인 실패군을 벗어난
State/Write/Compose/Read/Credit/LegalOutput 불변량은 없다.

## 절대 비모사성이 아니라 자원 분리

고정 유한 vocab에서 결정적 GLIM 계산은 TOKEN이 고정 compiler를 앞에 붙여 상수비용으로 모사할 수 있다.
따라서 다음 후보가 증명해야 할 것은 계산계급 분리가 아니라 다음 제한학습 자원 분리다.

```text
1. canonical literal이 online Write/Read에 계속 남는다.
2. token 전단사 치환 아래 equality/frequency 패턴이 같은 두 history에서
   GLIM partial relation execution이 다른 state transition을 만든다.
3. canonical compiler를 모르는 matched TOKEN/SHUFFLE이 같은 모델·표본·MDL 예산에서 더 어렵다.
4. 같은 총예산에서 TRUE가 exact-matched SHUFFLE/TOKEN보다
   natural nonlocal BPC >= 0.03, 적용질량 >= 5%, total description length 우위를 보인다.
5. Compose는 bounded exact이고 LegalOutput은 GLIM-C 계약을 지킨다.
```

OOV-only prior, static form similarity, offline partition regularizer, dense vector/matrix state, 명시 장부는 이
관문을 통과하지 못한다.

## 실행 판정

```text
NEW_READY_CANDIDATE = NONE
CODE = NOT_WRITTEN
CPU_RUN = NOT_RUN
GPU_RUN = NOT_RUN
DOCKER = NOT_RUN
NEXT = NATURAL_CANONICAL_LAW_MDL_SAMPLE_COMPLEXITY_EVIDENCE_AUDIT
```

`NO_NEW_HYPOTHESIS`는 현재 증거에서의 판정이며 연구 종료가 아니다. 위 조건과 비동형인 새 State 전이가
나올 때까지 탐색은 계속하되, 후보 없는 CPU/GPU 실험은 금지한다.
