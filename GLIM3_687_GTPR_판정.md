# GLIM3-687 GTPR 판정

## 결론

`KILL_GTPR_NO_LARGE_GLIM_OWNED_GAIN`.

10M, 300 step, T128/H192/L3/R48, 동일 1,189,145 trainable parameter 조건이다.

```text
BASE     5.26943827
TRUE     5.26185796   BASE 대비 +0.00758031
SHUFFLE  5.24531117   TRUE보다 +0.01654679 우수
TOKEN    5.24159926   TRUE보다 +0.02025870 우수
```

step0 최대 오차 0, 네 팔 파라미터 수·초기값·배치 동일, 11,172 텐서주소 고유,
빈도순 8등분 SHUFFLE의 1,804 Hangul 행 100% 이동, finite와 program 사용 감사가
통과했다.

조건부 저랭크 용량 자체는 BASE보다 좋아졌지만 실제 GLIM 텐서 배치는 임의 주소 두
대조군에 패배했다. 따라서 입력 리프트·동적 저랭크·조건부 전문가의 변형으로
재시험하지 않는다.

근거: `GLIM3_687_GLIM_TENSOR_PROGRAM_RECURRENCE_LOCAL.py`,
`GLIM3_687_GTPR_SMOKE.json`, `GLIM3_687_GTPR_1X_SEED687101.json`.
