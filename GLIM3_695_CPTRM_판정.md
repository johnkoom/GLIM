# GLIM3 695 CPTRM 판정

- 판정: `KILL_CPTRM_SCREEN_GATE_FAIL`
- 동일 1,000 step heldout BPC: TF `5.46007633`, GI `4.88169909`, TRUE `4.83769226`, SHUFFLE `4.84372377`
- TF 대비 TRUE: `+0.62238407 BPC`
- GLIM 부분주소 소유분(GI-TRUE): `+0.04400682 BPC`
- 정식 배열 소유분(SHUFFLE-TRUE): `+0.00603151 BPC`
- 파라미터: TF `20,294,400`, TRUE `20,281,205` (`-0.0650%`)
- 시간: TF `29.7746s`, TRUE `59.6703s` (`2.0041x`)
- 감사: finite/step0/causal/동일 role 파라미터/경로 사용 PASS

새 로그시간 텐서 기억은 짧은 학습에서 큰 절대 신호를 냈지만, 같은 파라미터의
Transformer보다 두 배 느리고 이득 대부분을 GLIM 부분주소가 없는 GI가 설명한다.
따라서 Transformer 승리나 GLIM 고유 초고성능 알고리즘으로 승격하지 않는다.

또한 입력 본체가 canonical GLIM58 사영이 아니라 학습 가능한 token embedding이었다.
후속은 code 폭·반감기·FFN을 조정하지 않는다. raw GLIM58이 입력, 부분주소 쓰기,
문맥 질의를 모두 관통하는 비동형 몸체만 새 후보로 허용한다.
