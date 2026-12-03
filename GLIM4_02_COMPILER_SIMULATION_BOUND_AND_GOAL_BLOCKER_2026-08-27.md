# GLIM4-02 compiler simulation 상한과 목표 차단 감사

## 판정

`BLOCKED__NO_ADMISSIBLE_NEW_PREDICTIVE_INVARIANT_AFTER_REPEATED_REDUCTION`

## 1. 닫힌 어휘 compiler simulation 정리

문자집합을 `Sigma`, 복호 가능한 GLIM 실행코드를 `phi: Sigma -> {0,1}*`라 하자.
GLIM bitstream을 받아 다음 문자분포를 내는 임의의 온라인 알고리즘 `A`가 있으면,
문자 입력을 받는 알고리즘 `B`를 다음처럼 만들 수 있다.

```text
B(x_t):
  bits = phi(x_t)        # 고정 compiler
  A에 bits를 순서대로 실행
  A의 GLIM grammar 확률을 그대로 문자확률로 반환
```

`B`의 likelihood와 출력은 `A`와 완전히 같고, 추가비용은 문자당 최대 코드길이만큼의
고정 compiler 실행뿐이다. 한글은 Unicode 음절 인덱스에서 초·중·종을 산술 분해한 뒤
작은 고정 획표로 GLIM을 만들 수 있으므로 corpus 크기와 model 크기에 따라 자라지 않는다.

따라서 복호 가능한 GLIM 표현만으로 일반 predictor보다 **점근적으로 더 작은 의미상태**나
더 강한 예측정보가 생긴다는 정리는 성립하지 않는다. TRUE 대 TOKEN/SHUFFLE 승리는
특정 제한 모델 안의 좋은 inductive bias를 뜻할 수는 있어도, compiler 사용이 허용된
일반 모델 전체와의 계산복잡도 분리는 아니다.

## 2. GLIM이 실제로 소유할 수 있는 범위

정리 뒤에도 남는 것은 다음뿐이다.

1. 제한된 표본·파라미터에서 canonical 부분구조 공유가 주는 절편 이득.
2. 학습에 없던 조합을 고정 compiler로 처리하는 open-world fallback.
3. XOR/popcount/event 실행이 실제 하드웨어에서 더 싼 경우의 지연·전력 이득.

닫힌어휘 장거리 의미관계 자체는 별도 일반 predictive engine의 문제다.

## 3. 이번 연속 차단

1. `Learning-State Machine`: fast-weight/TTT + 기존 GLIM compiler로 환원.
2. `relational XOR / Lie signature`: SHUFFLE 소유 또는 KPS/TAPES 상태폭발로 환원.
3. `orthogonal relation state`: online QR/RLS로 좌표만 바꾼 fast-weight.
4. `predictive program ecology`: log-loss expert mixture/context switching으로 환원.

모두 저장·선택·credit의 새 정보원을 만들지 못했다. 이름만 바꿔 합성시험을 열면 이미
반증된 계열을 다시 돌리는 것이다.

## 4. 현재 실측 경계

- GLIM4 100M `3.682599 BPC`, T64 `3.245217 BPC`.
- 40M->100M 하락: GLIM `0.312392`, T64 `0.741596 BPC`.
- exact 100M context key 집합만의 정보론적 하한 약 `197.70 MiB`, T64 전체 checkpoint
  `41.89 MB`의 `4.95x`.
- GLIM program head top-1024 압축은 SHUFFLE이 TRUE보다 `0.058987 BPC` 우수.
- word-program 재사용의 전체 heldout 적용질량 `0.0034715`, SHUFFLE 소유분 `0.000505`.
- PLSB/GRBE는 합성 조립·운반·국소 credit은 성공했지만 가변 자연 content query를 못 만들었다.

## 5. 재개에 필요한 새 정보

다음 중 하나가 생기기 전에는 코드·GPU 실험을 열지 않는다.

1. RWKV/xLSTM/attention/fast-weight/CTW/ledger와 동형이 아닌 구체적 predictive-state 식.
2. canonical GLIM 때문에 그 식의 state/update/sample 수가 compiler 포함 control보다
   구성적으로 줄어드는 증명.
3. GPU 모사가 아니라 실제 FPGA/ASIC/neuromorphic bit-event 비용 측정환경.
4. GLIM 독점 의미뇌가 아니라 `새 일반 뇌 + GLIM compiler`로 판정범위를 완화하는 사용자 결정.

현재 목표는 달성되지 않았다. 실험을 멈춘 이유는 성능 숫자가 나빠서가 아니라,
사전 환원문을 통과하는 새 알고리즘 후보가 없기 때문이다.

## 근거

- `GLIM4_02_THREE_BLOCK_BASE_HYPOTHESIS_REAUDIT_2_2026-08-27.md`
- `GLIM4_02_ORTHOGONAL_RELATION_STATE_PRE_EXPERIMENT_REDUCTION_2026-08-27.md`
- `GLIM4_02_PREDICTIVE_PROGRAM_ECOLOGY_PRE_EXPERIMENT_REDUCTION_2026-08-27.md`
- `GLIM4_02_EXACT_CONTEXT_TABLE_INFORMATION_LOWER_BOUND_2026-08-27.md`
- `GLIM4_01_PROGRAM_LOGIT_ORACLE_POST_AUDIT_2026-08-26.md`
- `GLIM4_DYNAMIC_BRAIN_NO_GO_2026-08-26.md`
- `GLIM4_02_SUCCESS_FAILURE_ROOT_CAUSE_AUDIT_2026-08-27.md`

