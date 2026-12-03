# GLIM4-P 연속 이론탐색 14차 — bidirectional lens 환원

작성일: 2026-08-29  
상태: `WRITE_READ_DUALITY_FORMALIZED__NO_NEW_MEMORY__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_14
```

## 발상

CELC 이후의 핵심 요구는 Write와 Read를 별도 gate로 두지 않고 같은 학습 객체가 소유하는
것이다. bidirectional programming의 lens는 이를 다음 법칙으로 형식화한다.

```text
get(put(S,v)) = v
put(S,get(S)) = S
```

문자열·트리·관계·그래프용 lens 언어는 이미 연구돼 있다.

근거: https://doi.org/10.1145/2213556.2213568

## GLIM lens 종이식

```text
State:       raw context tape T와 고정 lens program bank L.
Write(a,v):  T' = put_lens(T,a,v).
Compose:     lens composition.
Read(q,T):   get_lens(T,q).
Credit:      같은 lens의 put/get 공동 activation에 sequence loss를 귀속.
LegalOutput: GLIM-C branch intersection.
```

raw GLIM literal은 tape에서 소실되지 않고 get/put trace로 추적 가능하다.

## 환원

- 관계마다 focus/address를 남기면 tape·pointer·named register working memory다.
- focus 없이 고정 shared lens만 쓰면 finite rewrite/grammar rule이며 자연 재사용 법칙 질량
  `0.002122 choice-BPC` 문제로 돌아간다.
- 어떤 lens를 쓸지 latent similarity로 고르면 attention/CAM이다.
- proof로 lens를 고르면 CBPD이고, CBPD 자연 1M family는 이미 kill됐다.

lens law는 읽기와 쓰기의 **일관성**을 보장하지만, 자연 text에서 주소·내용·query를 발견하는
정보나 압축은 추가하지 않는다.

판정: `BLOCKED_REPEAT__LENS_IS_AN_INTERFACE_LAW_NOT_A_PREDICTIVE_STATE`.

## 남긴 것

향후 후보의 Write/Read 공동소유 검증에는 lens law를 사용할 수 있다. 그러나 lens라는 이름만
붙인 pointer/graph를 실행하지 않는다.

