# GLIM3-668 Probability-Floor Triadic Output Expert 판정

- 판정: `PF_TRIADIC_OUTPUT_FAIL`; 3시드·확대 금지.
- GLIM120 body `2.11952 BPC`.
- TRUE `2.17877` (`-0.05925`), TOKEN `2.16604`, SHUFFLE `2.17959`.
- TRUE는 TOKEN에도 `-0.01273`; SHUFFLE 우위 `+0.00083`은 CI가 0을 가로지름.
- 희귀·중간·고빈도 및 한글·비한글 모든 bucket에서 body보다 악화.
- 기술 감사는 통과했으므로 원인은 구현 오류가 아니라 닫힌 어휘의 강한 joint head에 불필요한 출력 분포를 섞은 것.

닫는 범위: GLIM120 known-token softmax에 고정 비율 구조 residual/expert를 섞는 계열.
다음 허용: body의 `<unk>` 질량 내부만 구조적으로 재분배해 known-token 확률을 정확히 보존하는 open-vocabulary 계층 softmax.
