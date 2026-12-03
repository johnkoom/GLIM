# GLIM4-P 연속탐색 Cycle 108 — AIA-RAPI 실행계약 사후감사

작성일: 2026-08-29  
판정: `INVALID_AS_FULL_RAPI__VALID_Z_ONLY_ABLATION_SEALED`

```text
NEW_CODE = NOT_AUTHORIZED
NEW_TRAINING = NOT_AUTHORIZED
GPU = NOT_USED
READY_FOR_APPROVAL = NO
```

## GOAL 잠금

목표는 raw GLIM choice에서 주소·내용 관계를 학습하고, 현재 query로 필요한 관계만 읽는 일반 예측기관이다. 응용과제, 외부 parser, dense embedding, 실패한 이형태 전역예측기의 threshold·seed·폭 변경은 허용하지 않는다.

## 1M 결과가 실제로 검사한 것

`GLIM4_P_AIA_RAPI_1M_LOCAL.py`는 AIA pair discovery와 exact legal output은 구현했다. 그러나 예측상태는 다음뿐이었다.

```text
State_t = sentence 안에서 과거에 출현한 pair_id의 집합
Read_t  = 활성 pair_id별 미래 GLIM-choice count의 평균
```

- stem/content는 `match_word`에서 추출됐지만 predictive rule key에 들어가지 않았다.
- occurrence address와 value는 저장되지 않았다.
- 모든 미래 target은 query 종류와 무관하게 같은 활성 pair 집합을 읽었다.
- `composition equality`는 `stem + decoded suffix == original word`만 검사했다.
- `S(A ++ B) = Compose(S(A),S(B))` 상태 합성은 검사하지 않았다.

따라서 `+0.000886 BPC`, TRUE-SHUFFLE `+0.0000207 BPC`는 다음만 반증한다.

> coda-conditioned allomorph pair 이름 자체를 sentence-wide feature로 뿌리면 강한 미래예측기가 되지 않는다.

이는 full RAPI의 `Write(address,value)`와 `Read(query,state)`를 반증한 결과가 아니다.

## 계약 대조

| 메커니즘 | Cycle107 요구 | 실제 1M 코드 | 판정 |
|---|---|---|---|
| State | closed E/D/H certificate + occurrence proof ledger | pair_id set | 미구현 |
| Write | occurrence address와 content value 분리 | pair_id만 추가 | 미구현 |
| Compose | fixed-Theta LFP 결합법칙 | suffix 문자열 재조립 | 다른 검사 |
| Read | current legal query에 도달한 proof만 선택 | 모든 future site에 같은 set | 미구현 |
| Credit | certificate별 causal path 승격·삭제 | pair-conditioned count | 부분구현 |
| LegalOutput | GLIM legal branch, mass 1 | mass error 0 | 구현 |

## 그래도 바로 재실행할 수 없는 이유

full RAPI를 정확히 구현하려면 pair_id 외에 content와 query가 필요하다. 현재 알려진 선택지는 다시 다음 삼분기로 환원된다.

1. exact content key를 보존: corpus-growing ledger/cache
2. content를 dense state로 압축: vector/fast-weight/attention
3. content rule을 symbolic하게 발명: anti-unification/ILP/program search이며 자연 적용질량과 탐색 하한 없음

즉 이전 구현이 불완전했다는 사실은 재실행 허가가 아니다. 주소와 query가 raw next-loss에서 함께 태어나는 새 비동형 연산이 아직 없다.

## 외부 메커니즘 대조

- ICML 2025의 Transformer variable-binding 분석은 residual stream을 addressable memory로 쓰고 attention head가 token position 사이를 routing한다고 보고한다. 성공 원인은 명시적 위치 메모리다: https://proceedings.mlr.press/v267/wu25j.html
- XLLM 2025 RPCRF는 먼 상호작용을 finite-state 구조로 처리하지만 regular pattern을 사용자가 공급한다. raw predicate/query birth 증거가 아니다: https://aclanthology.org/2025.xllm-1.4/

둘 다 현재 빠진 `raw address/query birth without memory or supplied pattern`을 제공하지 않는다.

## 다음 허가조건

새 예측 후보는 코드 전에 다음을 모두 보여야 한다.

1. pair_id가 아니라 `(address,value,query)`가 같은 self-supervised 객체에서 함께 생성된다.
2. exact ledger, vector state, supplied pattern으로 환원되지 않는 상태 불변량이 있다.
3. train-only natural nonlocal oracle가 local 대비 `>=0.05 BPC`, TRUE-SHUFFLE/TOKEN 각각 `>=0.03 BPC` 하한을 보인다.
4. Compose 결합법칙과 physical bit 비용식을 제시한다.

현재 판정은 `NO_NEW_HYPOTHESIS__ADDRESS_QUERY_BIRTH`다. 1M 결과파일은 유효한 Z-only ablation으로 보존하고, full RAPI 성공/실패 증거로는 사용하지 않는다.
