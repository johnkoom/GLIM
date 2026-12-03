# GLIM4-P Continuous Search Cycle 16

## 후보

과거 비트 이력 `H`를 미래 비트열 예측에 필요한 만큼만 보존하는 이산 predictive rate-distortion 상태:

`Z = argmin [ I(H;Z) - beta I(Future;Z) ]`

## 6개 기구

- State: 미래분포가 허용 왜곡 이내인 이력들의 동치류 `Z`
- Write: 새 비트 `b`가 오면 `Z' = delta(Z,b)`
- Compose: 비트열의 전이는 단일 비트 전이의 합성
- Read: `p(next bit | Z)` 또는 합법 문자열의 조건부 확률
- Credit: 다음-시퀀스 NLL 및 정보병목 목적
- LegalOutput: GLIM 비트 디코더가 허용하는 출력만 정규화

## 인과 갱신 감사

임의의 정보병목 군집은 같은 `Z`에 속한 두 이력에 동일한 비트를 붙였을 때 서로 다른 군집으로 갈 수 있다. 그러면 `delta(Z,b)`가 정의되지 않아 온라인 상태가 아니다.

이를 막으려면 군집이 오른쪽 합동(right congruence)을 만족해야 한다.

- 결정적 유한 동치류: probabilistic automaton / PDFA / causal-state merging
- 연속 또는 soft posterior: PSR/RNN류 잠재상태
- 이력별 예외 보존: context ledger

따라서 이 후보는 새 상태 불변량이 아니라 이미 폐쇄한 predictive quotient 계열로 환원된다.

## 논문 적합성 감사

`Learning is Forgetting: LLM Training As Lossy Compression`은 정보병목 관점의 분석이다. 실제 측정은 실수 벡터 hidden representation, cosine/softmax 추정, n-gram 문맥 근사를 사용한다. 비벡터 인과 상태의 Write 규칙이나 GLIM 부호가 상태를 더 작게 만든다는 증거를 제공하지 않는다.

## 기존 자연자료 대조

로컬 predictive quotient 계열은 이미 자연자료에서 다음처럼 음성이었다.

- connection/local: `-0.028605 BPC`
- second state: `-0.003192 BPC`
- coverage: `0.3695`

성공 원인은 확인되지 않았고, 같은 원리의 이름만 바꾼 재실험은 금지한다.

## 판정

`BLOCKED_REPEAT`

남기는 원리: 상태가 버리는 정보는 반드시 미래 출력과 무관하다는 검증을 받아야 한다. 다만 이 원리 자체는 새로운 State/Write를 만들지 않는다.
