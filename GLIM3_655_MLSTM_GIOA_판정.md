# GLIM3-655 mLSTM-GLIM Interaction Ownership Audit 판정

## 결론

**FAIL — mLSTM의 기존 이득을 GLIM 구조 상호작용으로 귀속할 수 없다.**

- 651과 cache·첫 10M·seed·schedule·eval starts·TRUE/TOKEN/SHUFFLE table SHA가
  전부 동일하다.
- heldout BPC: BASE `5.57214`, TRUE `5.57013`, TOKEN `5.57139`, SHUFFLE `5.57163`.
- BASE-TRUE `+0.00201` CI `[+0.00039,+0.00345]`.
- TOKEN-TRUE `+0.00126`, SHUFFLE-TRUE `+0.00151`; 사전 문턱의 약 1/12 수준이다.
- 651 Transformer의 같은 입력식 `+0.00830/+0.00649/+0.00102`보다도 커지지 않았다.
- step0 logits 오차 0, 네 팔 각 363,216 params, finite, 동일 초기값 감사 통과.

mLSTM은 좋은 범용 관계 몸통이지만, 이 계약에서 GLIM 구조잔차를 특별히 증폭하지
않는다. 따라서 “GLIM 전용 mLSTM 동역학”을 근거 없이 확장하지 않는다. 다음 발명축은
현재 강한 증거가 있는 OOV 조립 또는 packed-compute이며, closed-vocab body에는 작은
형태 부스터 이상을 주장하지 않는다.

코드 SHA256: `353fa6e8e48705e9f73dede300d1260393c530ce971b22633a577449a00f6c95`.
