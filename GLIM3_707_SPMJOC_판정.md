# GLIM3-707 SPMJOC 판정

## 결론

`KILL_SPMJOC_DEV_GATE_FAIL_FINAL_UNTOUCHED`

- 6개 chain-rule 순서의 대칭 혼합은 단일 순서보다 `+0.55976 BPC` 좋았다.
- 그러나 TRUE는 TOKEN보다 `-0.29668 BPC`, 빈도대 SHUFFLE보다 `-0.69580 BPC` 나빴다.
- generic에서 TRUE와 TOKEN은 사실상 동률(`-0.01099 BPC`)이었고, challenge에서
  TRUE는 SHUFFLE보다 `-2.25714 BPC` 나빴다.
- 질량 일치 uniform보다도 TRUE가 `-1.18691 BPC` 나빴다.
- dev 게이트 실패로 봉인 final의 score는 열지 않았다.

## 감사

- 네 팔 parameter: 모두 `318,296`, 초기값 최대 오차 `0`.
- 전체 `19*21*28` joint 확률합 최대 오차 `1.19209e-7`.
- step0 open loss 차이 `0`, future-prefix 오차 `0`, heldout raw-ID 누출 `0`.
- 이전 OOV 문자 1,113개와 새 cal/dev/final 108개의 overlap `0`.
- 외부 pretrained model/weight/embedding/teacher `0`.

## 닫는 범위

canonical 초중종의 factor 순서만 바꾸거나 여러 순서를 평균하는 unseen-output composer는
대격차 GLIM 알고리즘이 아니다. 대칭화 이득은 있지만 canonical 배열이 그 이득을
소유하지 않는다. order 수, 혼합온도, 보조 loss, open mass를 조정하는 인접 실험은 하지
않는다.

## 근거

- 코드 SHA256: `89d78074bcf652028df5e88129669a3ae1110c63dc656ac8cb3405d9e5012997`
- `GLIM3_707_SPMJOC_PROBE.json`
- `GLIM3_707_SPMJOC_1X_SEED707101.json`
