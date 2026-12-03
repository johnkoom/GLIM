# GLIM3-672 Two-Step Relational Backoff 판정

- 판정: `TWO_STEP_RELATIONAL_FAIL`; 확대 금지.
- 신규 cal/dev/final 문자 `54/54/54`, 이전 실험 overlap `0`, finite.
- 1천만 글자에서 TRUE는 dev가 `alpha=0.0`을 선택해 final이 uniform과 동일했다.
- TRUE의 uniform/TOKEN 우위는 `0.00000`, SHUFFLE 우위만 `+0.02969 BPC`.
- clean-stream gain `0.000000`; 사전 게이트 0/5.

671의 1-step 관계 신호는 진짜였지만 history를 한 글자 늘리면 희소성 때문에 사라졌다.
문맥 차수를 올리는 고정 관계표 축은 닫는다. 다음은 전체 조합 키가 아니라 여러 겹의
부분 비트 주소가 독립적으로 과거 후속을 조회하고, 증거가 있는 조각만 선택 결합하는
complementary memory를 설계한다.

코드 SHA256: `af72aad65516092f4b5bed34735086b39f995791bd2e67792a746e3847361c92`.
