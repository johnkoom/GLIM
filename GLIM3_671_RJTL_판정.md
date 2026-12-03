# GLIM3-671 Relational Jamo Transition Ledger 판정

- 판정: `RELATIONAL_JAMO_LEDGER_FAIL`; 4배·3시드 금지.
- fresh final 1,152회, 이전 시험과 overlap 0.
- TRUE `7.20390`, uniform `7.33985`: 절대 이득 `+0.13595 BPC`, CI `[0.10387, 0.16716]`.
- TOKEN 대비 `+0.11765`, CI `[0.08132, 0.15348]`.
- SHUFFLE 대비 `+0.13595`, CI `[0.10492, 0.16671]`.
- GLIM 소유권 두 gate는 통과했지만 사전 절대이득 `+0.50`, clean-stream `+0.001`은 실패 (`+0.000078`).

해석: 조각 간 전이 관계는 fresh 문자에서도 진짜지만 1-step 장부의 영향 범위가 작다.
다음 허용: 두 이전 글자의 component history를 쓰는 sparse/backoff 관계 장부 한 판.
