# GLIM4-P 연속 이론탐색 18차 — 양방향 문맥 치환대수 환원

작성일: 2026-08-29  
상태: `CYCLE_18_REDUCTION_COMPLETE__ACTIVE_SEARCH_CONTINUES`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_18
```

## 문헌 씨앗

Clark와 Eyraud의 substitutable context-free language 학습은 두 문자열이 같은 왼쪽·오른쪽
문맥에 나타나는 것을 관측해 syntactic congruence를 만들고, 그 동치류의 monoid 연산을
CFG 또는 reduction system으로 바꾼다. positive data만으로 제한된 CFL 계열을 polynomial
identification-in-the-limit 할 수 있다는 명시적 성공 원리가 있다.

## GLIM 후보식

- State: raw GLIM substring의 양방향 문맥 동치류와 causal parse frontier
- Write: 새 GLIM bit를 frontier에 scan하고 동치류를 갱신
- Compose: `[u] * [v] = [uv]`
- Read: frontier가 허용하는 다음 합법 GLIM branch의 가중합
- Credit: train-only 문맥지지, MDL, next-sequence log loss
- LegalOutput: GLIM-C grammar intersection

이 식은 prefix 미래분포만 합치는 predictive quotient와 달리 substring의 양쪽 문맥에서
구성범주를 발견한다는 점 때문에 처음에는 비동형 후보로 보였다.

## 과거 실험과의 동일성 발견

저장소의 `GLIM3_331Q -> GLIM3_351P`가 이미 ADIOS 계열의 exact 좌우문맥 치환을 자연
20MB에서 직접 감사했다. 351P는 계산 핑계를 없앤 exact 희소행렬 등가판이었다.

직접 관문 결과:

- 합의 발동률: `14.33% / 14.67% / 16.00%` (`>=20%` 실패)
- CCTC 대비 선택변화: `7.67% / 6.67% / 11.33%` (`>=20%` 실패)
- 대조군 대비 선택변화도 최대 `12.00%`로 `>=20%` 실패
- 독립 절반 고유 실마리 `>=128`, exact 등가, 무누출은 통과
- 답 개봉 및 성능 계산은 관문에 따라 실행하지 않음

즉 정보가 전혀 없었던 것이 아니라, 자연 예측기관의 주력 상태가 될 만큼 작동 면적이
나오지 않았다. 당시 계약은 실패 시 문맥폭, 부분일치, hierarchy, PPMI, 합의완화 수리를
금지했다.

Clark식 substring graph는 최악의 경우 train substring마다 node가 생기며, 논문도 원형
grammar가 비실용적으로 커질 수 있음을 명시한다. reduction system은 더 작을 수 있지만
parsing이 지수시간일 수 있다. 따라서 이를 붙이면 과거 치환법의 hierarchy 수리이거나
새 거대장부가 된다.

## 판정

`BLOCKED_REPEAT__EXACT_TWO_SIDED_SUBSTITUTION_ALREADY_FAILED_DIRECT_GATE`

## 근거

- `GLIM3_351P_겹문맥치환_exact희소가속_자연직접판카드.md` (git `0446671^`)
- `_glim3_351p_local/glim3_351p_exact_sparse_context_substitution_results.json`
- https://www.jmlr.org/papers/v8/clark07a.html
