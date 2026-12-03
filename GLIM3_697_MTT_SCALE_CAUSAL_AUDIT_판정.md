# GLIM3 697 MTT 규모 인과감사 판정

## 결론

`KILL_FIXED_MASS_FIXED_RANK_SCALING_AND_ROUTER_RESCUE`

678의 3시드 평균 utility는 `+0.10274 BPC`였지만 679의 80만-param 판은
`+0.03553 BPC`만 남겼다. 유지율은 `34.59%`다.

679의 각 평가창에서 정답 손실을 미리 보고 BASE/TRUE 중 더 좋은 모델을 고르는
불가능한 오라클도 `+0.06574 BPC`가 상한이다. 따라서 현재 95%-exact/rank8 가족은
라우터·게이트·혼합비 조정으로 `+0.1 BPC`에 도달할 수 없다.

GLIM 소유분 자체는 TOKEN/SHUFFLE 대비 `+0.03784/+0.04322 BPC`로 살아 있다.
그러므로 “GLIM 구조가 완전히 무효”가 아니라, 5% 꼬리만 구조화한 고정용량 접시가
강해지는 dense 몸통을 따라가지 못한 것이다. rank만 8에서 다른 숫자로 바꾸는 인접
실험은 근거가 없으므로 금지한다.

다음 후보는 출력 꼬리 보정이 아니라 GLIM 조립이 계산량 또는 상태용량의 규모법칙을
직접 바꾸는 몸체여야 한다.

## 근거

- 감사 코드: `GLIM3_697_MTT_SCALE_CAUSAL_AUDIT.py`
- 결과: `GLIM3_697_MTT_SCALE_CAUSAL_AUDIT.json`
- 입력: 봉인 678 3시드와 679 1시드 JSON만 사용
- 새 학습·GPU·heldout target 접근: 없음
