# GLIM3-670 Hybrid Escape-Jamo Tokenizer 사전설계

완성글자 softmax 조립을 버리고 rare/unseen 한글을 실제 출력 시퀀스로 바꾼다.

- train 빈도 `<=1024` 한글: `ESC, CHO, JUNG, JONG` 네 토큰.
- 그 외 문자는 기존 한 글자 토큰 유지.
- TRUE / exact token-ID base code / 빈도대 tuple-shuffle는 같은 확장 위치·어휘·파라미터·스케줄.
- 기존/666/667/669 문자를 제외한 새 54/54/54자를 train에서 UNK 처리하고 val에서는 네 토큰으로 복원.
- BPC는 encoded token이 아니라 원래 문자 수로 정규화.
- 1x gate: fresh final에서 TOKEN/SHUFFLE 각각 `+0.20 BPC`, global heldout windows에서 각각 `+0.02 BPC`, paired CI 양수.
- GLIM2-05의 one-shot factorized head와 달리 tokenizer stream 자체가 가변길이 자모 순서를 학습한다.

통과 전 4배·3시드 금지.

## 스모크 후 봉인값

- code SHA256: `a6dd5afbc190c363484e0a6cb24120b82fd0e960cb95b7dcde3159fc34ca0635`
- cal/dev/final SHA256: `bf4d87149d130e20595a909b71687406be14dce3bf8a2966ac8f69e18b2f7f7c` / `d2df79d979cf07e1a4b3b3af9d9a13b5e71e1efb8ae8a203f67c674471e82763` / `7d8755a819d2d038e13ad9083bc23c8fe2a5b39b7028dfae6ecba2a86ff5c281`
- fresh final 54자, validation 230회; 이전 모든 시험과 overlap 0
- train expansion `1.0636117x`, val `1.068178x`; 세 arm 길이 동일
- arm별 345,600 params, 초기 파라미터 오차 0, finite
- smoke: `HYBRID_ESCAPE_JAMO_SMOKE_PASS`, final loss 미평가
