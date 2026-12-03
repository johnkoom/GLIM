# GLIM3-673 Compositional Identity Dropout 판정

- 판정: `COMPOSITIONAL_IDENTITY_DROPOUT_FAIL`; 확대 금지.
- 전 팔 340,608 params, step0 eval logit error `0`, shared mask, finite.
- CLEAN `6.12101`, DROP `6.16899`, TRUE `6.12698`, TOKEN `6.08470`, SHUFFLE `6.14022`.
- TRUE는 DROP보다 `+0.04201`, SHUFFLE보다 `+0.01324` 좋았지만 CLEAN보다
  `-0.00597`, TOKEN보다 `-0.04228 BPC`였다.
- GLIM 구조는 identity corruption을 복구하지만, 닫힌 어휘에서는 random exact address가
  더 강하다. training-time 구조 복구를 full-LM 엔진으로 확장하는 축을 닫는다.

코드 SHA256: `00727d9176005d64c23d6da8b7d23dbba5acaf43d8e0d6ea6b183923973e3e89`.
