# GLIM4-P 연속 이론탐색 53차 — open-world 관계 cold-start 감사

작성일: 2026-08-29  
상태: `OOV_INPUT_PRIOR_CONFIRMED__RELATIONAL_EXTENSION_BLOCKED_BY_DIRECT_EVIDENCE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_53
```

## 활성 병목에 대한 질문

648/667에서 성공한 unseen Hangul input의 부분주소 조립을, 문자 embedding 보정이 아니라
GLIM-P의 동적 관계상태 cold-start 법칙으로 확장할 수 있는가?

## 확인된 성공 원인

### 648 SOCC

- 학습에서 완전히 가린 음절의 입력표현을 `UNK`와 canonical component 주소 사이에서 보정했다.
- 40M 3-seed에서 TOKEN/SHUFFLE의 최적 조립계수는 모두 0, TRUE만 0.10~0.20이었다.
- unseen input 뒤 known next-character에서 TRUE가 TOKEN/SHUFFLE보다 평균
  `+0.19607/+0.11572 BPC` 좋았다.

### 667 ICPF

- exact-ID causal memory가 있어도 GLIM body 확률을 최소 40% 남겼다.
- 40M 3-seed 평균 TRUE가 TOKEN/SHUFFLE보다 `+0.10776/+0.09192 BPC` 좋았다.

따라서 **미관측 음절의 첫 표현을 부분구조로 초기화하는 능력**은 GLIM 고유 양성이다.

## 관계상태 확장에 필요한 새 주장

입력 prior를 관계상태로 확장하려면 다음이 성립해야 한다.

```text
unseen character x = Compose(jamo parts)
=> WriteAddress(x) and ReadQuery(x)
   can be composed from part-level predictive relations
```

그러나 기존 직접증거가 이 사슬을 끊는다.

1. `phi -> mLSTM key` 직접 잔차는 50M에서 baseline보다 `-0.007889 BPC`, 등록관문
   `+0.020`에 실패했다.
2. product/tensor/tree operator인 707~711, KPS, TAPES는 flat/TOKEN/SHUFFLE보다 낫지 않았다.
3. relation macro와 predictive quotient는 자연 대조에서 실패했다.
4. exact-ID memory와 결합하면 성능은 나지만, 그것은 관측 successor 장부이며 새 관계법칙이 아니다.

## 적용질량 상한

648/667의 이득은 **훈련에서 완전히 미관측인 입력 음절 사건**에 한정된다. 이미 관측된 음절은
자유 lexical state가 더 정확하고, canonical prior가 일반 의미관계를 대신하지 못한다.

근본감사의 보수 계산대로 full-LM `+0.10 BPC`를 내려면 OOV 영향사건 질량이 대략
`51.0%~92.8%`여야 한다. 일반 닫힌 말뭉치에서는 성립하지 않는다.

## 여섯 메커니즘 감사

- `State`: component prior는 만들 수 있으나 동적 관계상태는 없음.
- `Write(address,value)`: unseen x의 주소는 조립되지만 x와 과거 value의 관계는 관측 전 없음.
- `Compose`: jamo input prior 합성은 검증됐으나 relation transition 합성은 실패.
- `Read`: known next-character posterior는 읽지만 임의 과거 relation 선택 query는 없음.
- `Credit`: 648 scalar calibration은 도달하나 장거리 write/read credit가 아님.
- `LegalOutput`: 기존 GLIM-C로 가능.

## 판정

```text
B in cycle52 = CLOSED_FOR_CURRENT_EVIDENCE

confirmed:
  canonical GLIM lowers cold-start input representation cost for unseen syllables

not supported:
  canonical parts compose dynamic semantic relation states
```

OOV 입력 성공을 일반 관계기억으로 확대하는 실험은 열지 않는다. 이 판정은 open-world 성공을
폐기하는 것이 아니라, 그 성공의 정확한 층을 `input prior`에 고정하는 것이다.

## 남은 입구

52차의 세 입구 중 현재 살아 있는 것은 둘이다.

```text
A. canonical GLIM residual update의 approximate Boolean circuit complexity 우위
C. compiler 절약분의 predictive-state capacity 재투자 우위
```

둘 다 `State/Write/Compose/Read/Credit/LegalOutput`을 새로 만들기보다는, 동일한 의미상태를
더 싸게 계산할 수 있는지의 문제다. 다음 감사는 C가 이미 LCC 재투자 결과로 충분히 닫혔는지
정확히 판정한다.

## 근거

- `GLIM3_648_SOCC_판정.md`
- `GLIM3_667_ICPF_4X3_판정.md`
- `glim_127_phi_to_k_50m_results.json`
- `GLIM_707_713_근본종합_2026-08-24.md`
- `GLIM4_P_CONTINUOUS_SEARCH_CYCLE52_BOUNDARY_HANKEL_RANK_INVARIANCE_2026-08-29.md`
