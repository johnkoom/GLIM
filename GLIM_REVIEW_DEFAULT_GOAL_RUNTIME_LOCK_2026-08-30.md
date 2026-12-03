# GLIM 재검토 결합 런타임 GOAL

작성일: 2026-08-30  
상태: `ACTIVE_RUNTIME_GOAL__USER_REQUESTED`

## 기준 목표

`GLIM_DEFAULT_GOAL.md`의 승인된 기본 목표를 유지한다. 이번에는
`GLIM_전체_성공실패_재검토_2026-08-30.md`의 인과 결론을 필수 제약으로 결합한다.

글림의 문자-비트 직접 치환과 합법 실행·조립 구조가 일반 벡터 임베딩의 전처리 장식으로
소실되지 않으면서, 말뭉치의 동적 의미·문맥 관계를 학습·보존·선택 읽기하는 GLIM 고유
일반 예측 알고리즘 후보를 도출한다.

## 이번 재검토가 잠근 성공 원리

후보는 다음 `정보 보존형 병목 일치`에서만 유도한다.

1. 말뭉치의 실제 조건부 증거를 버리지 않는다.
2. `Write(address,value)`에서 주소와 내용을 분리한다.
3. `Compose`가 순서·출처·binding을 보존한다.
4. 현재 문맥이 만든 query가 필요한 기록만 `Read`한다.
5. 실제 사용된 write/read 경로까지 `Credit`이 도달한다.
6. 출력은 합법 음절 전체의 joint probability다.
7. 압축은 결과를 바꾸지 않는 exact invariant가 있을 때만 허용한다.

현재 핵심 결손은 raw GLIM 관측에서 동적 address-value 관계와 선택 경로를 자생시키는
`route birth`다.

## 재시험 금지선

- 정적 GLIM 형상을 의미로 승격하지 않는다.
- supplied 의미주소를 자생 주소라고 부르지 않는다.
- binding을 잃는 평균·pooling·고정폭 압축을 반복하지 않는다.
- selector 없는 상태·장부의 폭·길이·decay만 늘리지 않는다.
- generic, local, synthetic 이득을 GLIM 일반 의미 성공으로 확대하지 않는다.
- 봉인 실패의 이름·노브만 바꿔 다시 실행하지 않는다.

## 후보 관문

모든 후보는 코드 전에 다음을 제출한다.

```text
State / Write / Compose / Read / Credit / LegalOutput
기존 계열 환원
자연 적용질량과 보수적 이득 상한
matched TRUE / SHUFFLE / TOKEN 반증조건
근본 구조 / 형식 계약 / 동일장치 공학 경로
```

전 후보가 닫히면 `NO_NEW_HYPOTHESIS`와 다음에 필요한 비동형 조건을 기록한다. 이때
코드·학습·GPU는 멈추지만 이론 감사는 계속한다. `READY_FOR_APPROVAL` 후보가 생겨도
별도 사용자 승인 전에는 실행하지 않는다. 승인된 후보만 1M -> 10M -> 50M에서 검증한다.

