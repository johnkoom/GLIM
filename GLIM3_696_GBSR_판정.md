# GLIM3 696 GBSR 판정

- 판정: `KILL_GBSR_SCREEN_GATE_FAIL`
- 동일 1,000 step heldout BPC: TF `5.43813801`, GI `4.85494041`, TRUE `4.85278606`, TOKEN `4.84445000`, SHUFFLE `4.84251022`
- TF 대비 TRUE: `+0.58535194 BPC`
- GLIM 부분주소 소유분(GI-TRUE): `+0.00215435 BPC`
- 정식 배열 소유분: TOKEN-TRUE `-0.00833607`, SHUFFLE-TRUE `-0.01027584 BPC`
- 파라미터: TF `20,294,400`, TRUE `20,291,285` (`-0.01535%`)
- 시간: TF `29.5845s`, TRUE `96.9361s` (`3.2766x`)
- 감사: finite/step0/causal/동일 role 파라미터/경로 사용 PASS

raw GLIM58을 입력·쓰기·질의에 관통시킨 successor recurrence 자체는 큰 절대 신호를 냈다.
그러나 GLIM 부분주소 소유분은 사실상 0이고 TOKEN·SHUFFLE 주소가 TRUE보다 더 좋았다.
속도도 Transformer의 3.28배라서 성능 원인은 GLIM이 아니라 범용 순환 몸체다.

따라서 GBSR은 폐기한다. code 폭·decay·FFN·gate 조정, 시드 추가, 4배 확장은 금지한다.
후속 후보는 canonical GLIM 배열이 깨지면 계산 규칙 또는 일반화가 직접 붕괴하는 구조만 허용한다.

## 봉인 근거

- code SHA256: `e16c9323a3059e85094438644270e7d5fc26fa03a39677fe2037b2af972b9a8a`
- result: `GLIM3_696_GBSR_SCREEN_SEED696101.json`
- full plate: `GLIM3_696_GBSR_FULL_PLATE_PROBE.json`
- smoke: `GLIM3_696_GBSR_SMOKE.json`
