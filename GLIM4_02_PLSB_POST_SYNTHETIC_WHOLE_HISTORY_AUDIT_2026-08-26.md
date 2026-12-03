# GLIM4-02 PLSB 합성실험 후 전체 실패사 감사

작성일: 2026-08-26  
판정: `SYNTHETIC_CAPACITY_PASS__NATURAL_EXPERIMENT_BLOCKED_BY_CREDIT_AND_CLOCK_GAP`

## 직접 결과

봉인 정확성 문턱과 성능 문턱을 모두 통과했다.

| 항목 | 결과 |
|---|---:|
| 모델 파라미터 | 15,547 |
| held-out 초·중성 조합 | 16종, 128표본 |
| 지연 선택사건 중앙값 / 최솟값 | 81 / 77 |
| TRUE held-out target BPC | 5.311710 |
| SHUFFLE held-out target BPC | 30.219795 |
| RESET held-out target BPC | 13.624532 |
| SHUFFLE-TRUE | +24.908085 BPC |
| RESET-TRUE | +8.312822 BPC |
| TRUE / SHUFFLE bit accuracy | 87.12% / 60.91% |
| TRUE 발화율 | 14.22% |
| query-before-observe 누출 | 0 |
| strict reload BPC 오차 | 0 |

이 수치는 자연어 BPC가 아니다. `초성 A와 중성 B를 64선택사건 밖에서 가져와 처음 보는
A/B 음절을 조립`하는 합성 목표문자 BPC다.

## 맞는 해석

1. 예전 GLIM SNN과 달리 이번에는 RWKV/GRU가 뒤에서 사고하지 않았다. 스파이크 몸통
   자체가 81선택사건 지연을 건너 구조를 보존했다.
2. RESET 악화는 목표 직전까지 남은 지속상태가 실제 예측에 쓰였음을 보인다.
3. 길이완전일치 SHUFFLE의 붕괴는 canonical GLIM의 초·중성 분해가 미관측 조합 일반화의
   주인임을 보인다.
4. 따라서 `GLIM 부분구조 + 지속 스파이크 상태`는 open-world 조립용 계산기재로 성립한다.

## 틀린 해석

1. `+24.91 BPC`를 자연어 이득으로 환산하면 틀리다. 시험 자체가 GLIM 조립법과 같은
   함수이므로 canonical 부호가 유리하도록 설계된 소유권 시험이다.
2. SNN이 일반 RNN보다 좋다는 증거가 아니다. 동파라미터 analog recurrent control이 없다.
3. 새 GLIM 학습법이 생긴 것도 아니다. credit은 surrogate-gradient BPTT가 전역으로 풀었다.
4. 자연 의미·장거리 선택을 해결했다는 증거가 아니다. 어떤 초성과 중성을 기억할지는
   marker가 외부에서 알려줬다.
5. 속도·전력 우위 증거가 아니다. 현재 구현은 GPU 위 dense float recurrence다.

## 전체 실패사와의 관계

### 기존 no-go를 뒤집은 부분

- `GLIM2_01_COLAB.py`의 LIF는 문자 인코더 장식이었고 no-LIF보다 나빴다. PLSB는 차용
  sequence body 없이 처음으로 스파이크 상태가 직접 장거리 조립을 수행했다.
- CELC는 오래된 비트를 운반했지만 무엇을 읽을지 몰랐다. PLSB 합성시험은 marker와
  전역 BPTT가 write/read를 지정했기 때문에 실제 선택이 가능했다.

### 기존 no-go와 그대로 일치하는 부분

- `GLIM4_DYNAMIC_BRAIN_NO_GO_2026-08-26.md`가 허용한 GLIM 소유축은 부분구조 공유,
  미관측 글자 조립, bit 실행효율이었다. 이번 성공은 정확히 첫 두 축이며 일반 의미정보
  추가가 아니다.
- 700/701에서 generic dense recurrence는 강했지만 자연 TRUE가 TOKEN/SHUFFLE를 못
  이겼다. PLSB도 몸통은 dense recurrence이고 자연어 검증은 아직 0건이다.
- CELC의 핵심 미해결은 W(쓰기)-R(읽기)-C(지연 credit)였다. PLSB는 C를 BPTT에 맡겨
  문제를 우회했지 GLIM 국소법으로 해결하지 않았다.
- CEPS는 선택사건마다 predictive state를 갱신해 문자 의미시계와 출력 조립시계를 섞었다.
  PLSB도 현재 이 두 시계를 아직 분리하지 않았다.

## 자연실험을 지금 열 수 없는 근본 이유

현재 구조는 다음 두 조건을 못 채운다.

```text
학습 차집합 없음:
  write synapse, read synapse, delayed credit가 별개이며 BPTT가 결합

시간 차집합 없음:
  문자 내부 조립 10~20회와 장기 의미상태 갱신이 같은 recurrent clock
```

따라서 바로 자연 corpus를 돌리면 `CEPS의 choice-clock 혼합 + 700/701의 generic dense
recurrence` 재시험이 된다. 합성 성공만으로 그 재시험을 허가할 수 없다.

## 다음 이론 관문: boundary-commit phase eligibility

다음 코드를 만들기 전 아래 식을 먼저 구성해야 한다.

1. 문자 내부 선택비트는 초·중·종 고정 dendrite를 순서대로 충전한다.
2. 문자 경계에서만 하나의 sparse macro-spike를 발화해 장기상태를 한 번 갱신한다.
3. 다음 문자 선택비트는 그 macro-state를 `q` 고정 경로로 읽는다.
4. 읽기에 기여한 동일 연결의 eligibility만 다음비트 오차가 수정한다.
5. 학습 메모리는 BPTT 길이와 무관한 O(E)이며, E는 고정 sparse 연결 수다.
6. 같은 회로의 TRUE/SHUFFLE/TOKEN 자연 train-only 적용질량으로 `>=0.10 BPC` 보수
   하한이 나오기 전 GPU 자연실험은 금지한다.

이 관문이 성립하면 PLSB는 `합성 조립기`에서 `GLIM 전용 사고기관 후보`로 넘어간다.
성립하지 않으면 이번 결과는 유효한 open-world 조립 성공으로만 보존하고 자연 의미뇌
계열은 닫는다.

## 산출물과 SHA-256

- 계약: `GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_CONTRACT_2026-08-26.md`
  - `C5C785C082D928EBA363B9D18CB298A84F5CF7F348C9216188C74982868DA8C1`
- 코드: `GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_LOCAL.py`
  - `8D1C8DA421E9F4BD178105D6E51546B55827ABA11A15F43D62E27E6145580531`
- exact audit: `GLIM4_02_PLSB_AUDIT_2026-08-26.json`
  - `C22EF705FEE8CA6F49F2C939F6542526D20776C4018D7A051D2EEF44E42FBA18`
- 결과: `GLIM4_02_PLSB_SYNTHETIC_RESULT_2026-08-26.json`
  - `392DCB02A2F43F4F8654D9926C118E315D7BFC92EBB1C28CECF82C5266804E12`
- checkpoint: `GLIM4_02_PLSB_SYNTHETIC_2026-08-26.pt`
  - `C69EE536A19FB1E9CDB48153E7AE5CBB61105816560F8AC9EC2E361E927F681A`
