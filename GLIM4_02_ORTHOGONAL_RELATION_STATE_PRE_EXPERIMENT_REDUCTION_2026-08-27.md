# GLIM4-02 직교 관계 상태 사전 환원 감사

## 판정

`REJECT_BEFORE_CODE__ONLINE_QR_IS_RECONDITIONED_FAST_WEIGHT`

## 후보

원시 GLIM 비트 관계를 온라인 QR/Gram-Schmidt로 직교 기저 `Q_t`에 넣고,
값 계수 `C_t`를 저장한 뒤 현재 질의 `q_t`를 `Q_t`에 투영해 읽는 상태를 검토했다.

## 대수적 환원

과거 key 행렬을 `K_t = Q_t R_t`로 쓰면, 직교 기저에서의 읽기는

```text
o_t = C_t (Q_t^T q_t)
```

이다. `C_t`를 최소제곱으로 갱신하면 원래 좌표의

```text
W_t = V_t K_t^T (K_t K_t^T + lambda I)^-1
o_t = W_t q_t
```

와 같은 함수족이다. QR은 `W_t`의 조건수를 개선하는 좌표변환이지 새로운
관계 선택·기억 용량·장거리 credit 원리가 아니다. 기저가 가득 찬 뒤의 삭제도
기존 fast-weight/slot memory의 eviction 문제를 그대로 남긴다.

## 로컬 중복 근거

- `GLIM3_641_ERASE_WRITE_MATRIX_BODY_LOCAL.py`: key축 erase/value축 write 행렬 상태.
- `GLIM3_641_ERASE_WRITE_MATRIX_BODY_SMOKE.json`: 4.538M 대 4.536M 동파라미터에서
  행렬 몸통 이득은 `0.009089 BPC`로 `0.03` gate 미달, 속도는
  `0.1336 step/s` 대 Transformer `13.4321 step/s`였다.
- `GLIM4_02_THREE_BLOCK_BASE_HYPOTHESIS_REAUDIT_2_2026-08-27.md`: fast-weight의
  이름·좌표계만 바꾼 후보 금지, GLIM program layer가 update/state/sample 수를
  구성적으로 줄여야 한다는 다음 후보 허가조건.

## 결론

직교화는 수치 안정화 공학으로는 쓸 수 있지만 GLIM 고유 사고기관 발명은 아니다.
합성 실험과 GPU 실행을 열지 않는다.

