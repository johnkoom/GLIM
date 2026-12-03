# GLIM3-679 STMT 4X 판정

## 결론

`SCALE_TRANSFERRED_MTT_FAIL`

- 40M·1200step·seed679101, 전 팔 `802,752` params.
- BPC: BASE `5.02433`, TRUE `4.98880`.
- utility `+0.03553`, 95% CI `[+0.02124, +0.05045]`.
- 678 평균의 50% 유지 기준 `+0.05137` 미달.
- additive 대비 `+0.02598`, TOKEN/SHUFFLE 대비 `+0.03784/+0.04322`는 통과.
- step0 최대 오차 `9.5367e-7`, finite, 동일 예산 감사 통과.

679 추가 시드와 인접 미세변형은 실행하지 않는다. 678은 33만-param full-character LM에서
재현된 후보로 유지하되, 80만-param 전이는 검증되지 않은 것이 아니라 이번 계약에서 실패했다.

## 봉인 근거

- code SHA256: `4a758a4a48d337e9726974965ccf646211457691359a5f40212fb3ab0f873cf6`
- dependency 678 SHA256: `d68479e182793b3c8399ed4db6007ba53801289926db7871f0a737983a5316c6`
- result: `GLIM3_679_STMT_4X_SEED679101_20260823.json`
