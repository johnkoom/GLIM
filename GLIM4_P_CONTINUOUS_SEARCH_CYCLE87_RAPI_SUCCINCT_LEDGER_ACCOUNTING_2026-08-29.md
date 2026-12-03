# GLIM4-P 연속탐색 Cycle 87 — RAPI succinct 장부와 parameter 회계

작성일: 2026-08-29  
대상: `GLIM4-P/RAPI`  
상태: `SUCCINCT_LEDGER_BACKEND_SURVIVES__NOT_A_NEW_PREDICTIVE_HYPOTHESIS`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NO
```

## 활성 GOAL 카드

```text
활성 GOAL:
  GLIM 문자-비트 직접치환과 합법 실행·조립을 유지하면서
  동적 관계를 학습·보존·선택 읽기하는 고유 일반 예측기관.

현재 병목:
  RAPI는 종이상 여섯 메커니즘이 있지만 자연 certified predicate가 없고,
  큰 relation ledger가 작은 parameter의 이점을 총메모리에서 지울 수 있다.

이번 감사의 직접 메커니즘:
  certified relation key를 저장하지 않고 값만 entropy 하한 근처에서 복구하는
  succinct static retrieval을 RAPI의 저장 backend로 환원한다.

직접 측정값:
  Theta bytes, relation 수 n, value bits r, membership bits f,
  total deployed bytes, query latency, rebuild cost, TRUE/SHUFFLE/TOKEN의 n과 BPC.

우회 방지:
  새 응용이 아니라 RAPI State/Read의 총비용을 직접 줄일 수 있는지 판정한다.
```

## 새 문헌 양성 — 주소를 저장하지 않는 exact known-key retrieval

정적 key 집합 `S`, `|S|=n`과 각 key의 `r`비트 값 `v(k)`가 있을 때 retrieval data
structure는 `k in S`인 질의에 정확한 `v(k)`를 돌려주되, `k not in S`에는 임의 값을
돌려줘도 된다. 이 문제의 정보하한은 `nr`비트다.

Dietzfelbinger-Pagh는 key 집합 자체를 저장하지 않고 이 하한에 임의로 가까운 정적 retrieval
구조를 보였다. 최신 Ribbon 계열도 `(1+epsilon)nr`에 가까운 실용 구조를 연구한다.

- https://arxiv.org/abs/0803.3693
- https://doi.org/10.1145/3785417

따라서 임의의 이진 관계 `n`개가 있다고 해서 `n * full_address_bits`를 반드시 저장해야
하는 것은 아니다. query가 key를 이미 계산할 수 있고 known-key만 묻는다면 값 정보의 하한인
`nr` 근처까지 내릴 수 있다.

이것은 Cycle58의 `n log2(|V|)` arbitrary-binding 하한을 깨는 것이 아니라 거의 달성한다.
여기서는 값집합 `|V|=2^r`이므로 그 하한이 정확히 `nr`이다. 주소정보를 없애도
**관계값 `nr`비트는 남는다.**

## 미등록 key 문제

자연 생성 중 만든 query가 `S`에 없을 수 있으므로 known-key retrieval만으로는 안전하지 않다.
membership fingerprint `f`비트를 함께 두고 실패하면 shared law로 backoff해야 한다.

```text
static ledger bits
  approximately (1 + epsilon) * n * (r + f)

false positive probability
  approximately 2^(-f)
```

exact membership를 요구하면 key set 구별정보가 다시 필요하다. 또한 정적 구조는 새 관계를
즉시 삽입할 수 없으므로 prompt 중 write는 작은 동적 delta에 쓰고, 배포 장부는 offline에서
재구축해야 한다. xor/Ribbon류의 빠른 소형 조회가 이 제약을 없애지는 않는다.

Xor filter의 실측은 100M key에서도 약 9.8 bits/key의 8-bit fingerprint와 32ns 수준의
membership query를 보고했지만, 이는 predictive value retrieval이나 GPU end-to-end LM
속도가 아니라 CPU 정적 membership 결과다.

근거: https://arxiv.org/abs/1912.08258

## RAPI-SR 저장 backend의 여섯 메커니즘 환원

```text
State:
  (Theta_certificate, R_static, Delta_prompt, GLIM-C state)

Write(address,value):
  closed E/D/H certificate가 만든 canonical relation key k와
  quantized branch residual v를 Delta_prompt에 쓴다.
  offline freeze 때 S의 모든 (k,v)를 R_static으로 compile한다.

Compose(S_A,S_B):
  fixed Theta/R_static 아래 occurrence time을 shift하고
  Delta_A와 Delta_B를 충돌 없는 namespace로 합친다.

Read(query,state):
  현재 GLIM legal choice와 certified arguments로 k를 계산한다.
  membership이 통과하면 R_static/Delta에서 v를 읽고, 아니면 shared law로 backoff한다.

Credit:
  Cycle84의 closed-bundle Delta J에
  (r+f) * distinct_relation_count와 rebuild/query 비용을 넣는다.

LegalOutput:
  읽은 residual은 GLIM-C가 허용한 branch logit에만 더하고
  그 site의 모든 legal branch에서 exact normalize한다.
```

이 식은 구현 가능한 storage compiler다. 그러나 `Compose`가 보존하는 relation 수만큼
`Delta`가 성장하고, 어떤 key를 만들고 언제 읽을지는 여전히 RAPI의 natural certificate에
의존한다. 저장 backend가 address/query birth를 발명하지 않는다.

## parameter 수와 학습정보량의 구분

배포 후 예측을 바꾸는 `R_static`의 bit는 gradient parameter가 아니어도 학습자료에서 얻은
모델 상태다. 같은 predictor는 그 bit를 ROM/Boolean circuit weight로 재명명할 수도 있다.
따라서 trainable scalar 수는 표현방식에 따라 바뀌지만 총설명길이는 그렇지 않다.

```text
nominal parameter win:
  bits(Theta_RAPI) << bits(weights_Transformer)

fair deployed-memory win:
  bits(Theta_RAPI)
  + bits(R_static)
  + p95 bits(Delta_prompt)
  < bits(weights_Transformer) + p95 bits(KV_cache)
```

첫 식만 통과하면 “작은 파라미터”는 맞지만 “작은 모델”은 아니다. 비모수 LM도 external
datastore에 training example을 명시적으로 기억하고 retrieval overhead가 커진다는 실증이 있다.

근거: https://aclanthology.org/2021.emnlp-main.461/

## GLIM 고유분 감사

### 실제로 GLIM이 맡을 수 있는 부분

- embedding lookup 없이 canonical relation key의 proper-part를 실행한다.
- forced transition과 불법 branch를 저장·채점하지 않는다.
- 같은 자모 proper-part law를 여러 합법 음절에 공유한다.
- 미등록 full syllable도 constituent key가 있으면 조립한다.

### generic인 부분

- static retrieval, hashing, fingerprint, quantized residual, delta overlay.
- arbitrary key-value mapping의 `nr`비트 하한과 near-optimal packing.

TOKEN과 SHUFFLE도 같은 retrieval backend를 쓸 수 있다. 따라서 GLIM 소유권은 구조 이름이
아니라 다음 조건에서만 생긴다.

```text
n_TRUE * (r_TRUE + f_TRUE) < n_CONTROL * (r_CONTROL + f_CONTROL)
and
BPC_TRUE <= BPC_CONTROL - 0.03
```

현재 reusable GLIM relation law ownership은 `0.002122 choice-BPC`이고, Cycle86에서
ownership·비국소성·5% 적용질량을 함께 만족한 자연 certificate는 없었다. 즉 이 backend가
저장할 **GLIM 고유 유용관계**가 아직 없다.

## 과거 실패 환원

| 구성 | 환원 | 판정 |
|---|---|---|
| raw suffix/context를 전부 static retrieval에 저장 | exact ledger/LCC/GLIM4-01 | 반복 금지 |
| full-token relation key를 압축 저장 | token-ID exact memory | GLIM 고유 아님 |
| 조사·종성 key만 저장 | Cycle74 morphology normalizer + ledger | scope/query 미해결 |
| predictive quotient를 value로 저장 | 기존 quotient/Boolean state | 자연 BPC 반례 |
| RAPI certified key만 저장 | 새 예측대수 아님 | backend로만 보존 |

succinct retrieval은 기존 exact dictionary와 **저장표현은 비동형**이지만 예측함수와
State/Write/Read 의미는 동형이다. 따라서 새 general predictive hypothesis로 승격할 수 없다.

## 판정

```text
맞음:
  큰 비트장부와 획기적으로 작은 trainable parameter는 양립한다.
  key를 별도 저장하지 않는 정적 장부는 관계값 정보하한 근처까지 갈 수 있다.

틀림:
  작은 parameter 수만으로 Transformer보다 작은 모델이라고 결론낸다.
  succinct 장부가 자연 relation key와 query를 스스로 만든다.

미확인:
  RAPI 자연 certificate가 발견된 뒤 전체 저장량·속도까지 Transformer를 이긴다.
```

최종 상태는
`NEEDS_EVIDENCE__RAPI_CAN_HAVE_A_NEAR_ENTROPY_LEDGER_BUT_STILL_LACKS_A_GLIM_OWNED_NATURAL_CERTIFICATE`.

RAPI-SR은 독립 실험후보가 아니라 자연 certificate가 생겼을 때 쓸 storage compiler로
보존한다. 코드·학습·GPU는 열지 않는다.
