# GLIM3-670 Hybrid Escape-Jamo Tokenizer 판정

- 판정: `HYBRID_ESCAPE_JAMO_FAIL`; 4배·3시드 금지.
- fresh final 원문 문자 BPC: TRUE `25.1721`, TOKEN `24.1513`, SHUFFLE `25.5105`.
- TRUE는 TOKEN에 `-1.0208 BPC`; SHUFFLE 대비 `+0.3385`지만 CI가 0을 가로지름.
- global 원문 문자 BPC: TRUE `6.34391`, TOKEN `6.33374`, SHUFFLE `6.35437`.
- global TRUE는 TOKEN에 `-0.01072`, SHUFFLE 대비 `+0.01133`이며 승격선·CI 모두 실패.
- 6.36% train 길이 증가와 동일 모델/스케줄/파라미터 감사 통과.

닫는 범위: rare Hangul을 고정 `ESC+초+중+종`으로 직렬화하면 GLIM 구조가 exact token-ID 부호보다 낫다는 주장.
