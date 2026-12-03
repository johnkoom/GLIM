# GLIM3-680 PASL 4X 판정

## 결론

`PARTIAL_ADDRESS_LEDGER_FAIL`

- BASE `5.04687`, TRUE `4.92235`, TOKEN `4.85944`, SHUFFLE `4.95097` BPC.
- TRUE utility `+0.12452`, 95% CI `[+0.11327,+0.13578]`.
- TRUE의 셔플 소유권 `+0.02862`, CI `[+0.02178,+0.03587]`.
- exact token-ID 장부가 TRUE보다 `+0.06291`, CI `[+0.04638,+0.07893]` 우세.

후속장부 자체는 강하지만 GLIM 고유 알고리즘이 아니라 token n-gram 우위로 판정한다.
slot·smoothing·alpha·support 문턱의 인접 변형은 실행하지 않는다.

## 감사

- 공유 body와 각 팔 `802,752` params, sidecar trainable params `0`.
- 각 장부 `196,608` 슬롯, `3,145,728` bytes 동일.
- step0 logits `0`, strict-load missing/unexpected `0/0`, finite.
- code SHA256: `7c92f83c4ebc755cec5aa62300fc86f6671999bdeef5338588031c739e053968`
- checkpoint SHA256: `177e5b5f80aa3680a165ad8a2c34462af1dab990469c2883cafe35ee2811d87c`
- result: `GLIM3_680_PASL_4X_SEED680101_20260823.json`

## 계약 버그 조사

최초 본판은 TRUE 1단계 고유 간선 `30,994 < 65,536` 때문에 점수 개봉 전 중단됐다.
원인은 슬롯 용량과 실제 사용 간선을 같은 값으로 강제한 구현이었다. 용량은 고정하고
미사용 슬롯을 0 패딩하도록 고쳤으며, 회귀시험·스모크 후 같은 봉인 설정을 재실행했다.
