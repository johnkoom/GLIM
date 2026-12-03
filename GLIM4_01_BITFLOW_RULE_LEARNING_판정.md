# GLIM4-01 BitFlow Rule Learning 판정

판정: `PASS_BITFLOW_RULE_LEARNABILITY`

| 과제 | learned BPC | global 대비 | 정확도 |
|---|---:|---:|---:|
| COPY13 + 2% noise | 0.156868 | +0.841674 | 0.9726 |
| XOR5_17 + 2% noise | 0.136820 | +0.863200 | 0.9809 |
| uniform legal GLIM grammar | 0.912324 | +0.066150 | 0.6000 |

- 상태는 packed `uint64` shift register다.
- 학습값은 Boolean clause의 `must_one/must_zero` 정수 mask와 vote별 정수 count다.
- gradient, float shadow weight, embedding, dense hidden state는 사용하지 않았다.
- float/log는 untouched test BPC 계산에만 사용했다.
- 독립 train/cal/test stream을 썼다.
- 재실행 task hash `9195bf369d2a9f355e8e9c65764323d2bcca00de6a6dfa13409e650f2e8aacff`
  일치를 확인했다.

## 정확한 의미

GLIM bit history 위에서 한 literal COPY와 두 literal XOR 관계를 실제로 학습할 수 있음이
확인됐다. 따라서 `비트흐름은 학습 불가능하다`는 가설은 기각한다.

01의 `W=32` 관측 이력은 완성 단어를 장기 보존하지 않는다. 이 결과는 단어 의미나 자연
LM 성능 증거가 아니다. 다음 질문은 문자 경계를 지나도 유지되는 **학습된 recurrent
bit-state**가 서로 다른 단어 흐름을 분리하는가다.

## 근거

- code: `GLIM4_01_BITFLOW_RULE_LEARNING_GATE.py`
- code SHA256: `e26e701987cd567d0ac807d9e0006fc369fbdc10e57f6bee716f18556428be29`
- result: `GLIM4_01_BITFLOW_RULE_LEARNING_GATE.json`
- result SHA256: `7a26ecba7f2ffb3ffd72ce3e526fa00388f5cd8b58cef03f91545f64ac685e28`
