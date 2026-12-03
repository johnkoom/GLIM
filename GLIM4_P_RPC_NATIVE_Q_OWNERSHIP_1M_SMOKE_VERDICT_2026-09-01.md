# GLIM4-P/RPC 1M 글림 고유성 비교 판정

날짜: 2026-09-01  
판정: `SMOKE_PASS`

## 결과

- 구현 검사: `True`
- GLIM OOV 고유성: `None`
- TRUE OOV BPC: `None`
- 가장 강한 대조: `None`
- 가장 강한 대조 OOV BPC: `None`
- TRUE 이득: `None`
- TRUE 저장량이 SHUFFLE보다 작음: `True`
- TRUE 저장량이 TOKEN보다 작음: `False`
- 최대 메모리: `338911232` B
- GPU 사용: `0`

## 경계

관계장부의 품질 이득은 generic이다. 이번 검사는 처음 보는 단어의 글자 예측에서 canonical GLIM 구조만 따로 심판한다.
한 규모 결과이므로 통과해도 다점 기울기나 Transformer 우위를 뜻하지 않는다.

결과 SHA-256: `00badf0d8d877ec0b6922c9020b0bdf4bae05a84fcb94c07d1d4ed083895e680`
