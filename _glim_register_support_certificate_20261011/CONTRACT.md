# 추가 관계 상태의 지원 제약: 축소된 부품 검사

2026-10-11. 활성 GLIM_DEFAULT_GOAL.md에 따른 작은 CPU 검사다. 기존 2026-10-09 학습 계약과 코드는 수정하지 않는다. 그 계약은 실행 전이며 이번에는 학습 4회와 후보 탐색 1655회를 생략한다.

질문: 첫 local 상태의 초성 C1/C2 관측이 0이면, 그 상태의 관측만 분할하는 memory Read가 해당 출력 확률을 올릴 수 있는가? 이 제약 때문에 다음 후보는 다른 local 상태에서 배운 반응을 공유할 수 있어야 하는가?

LM 연결: 희소하거나 새로운 문맥에서 이미 배운 관계를 재사용하려면, 현재 문맥의 빈도만 분할하는 것으로 충분한지 판단한다. GLIM 비트는 기존 LAST 조건과 어절 경계 상태 전이에 사용한다. 이번은 합성 지원 제약 검사이며 한글 구조의 고유 품질·속도 우위를 검증하지 않는다.

입력은 닫힌 `_glim_word_clock_learning_diagnostic_20261009`의 기존 TRAIN_ROWS, FROZEN_MODELS, FREEZE, RESULT와 사전 정의 generate 함수, 기존 CODEC다. 모두 노출된 합성 개발 자료다. 함수 정의만 AST로 추출하며 과거 상위 학습 코드는 실행하지 않는다. 부모 REC bit1/table3과 tau64를 고정한다. 새로운 자연 원문, GPU, 외부 모델, ALERGIA와 B141은 실행하지 않는다.

`bank/core/features/learner`는 닫힌 분리 상태 구현의 source를 그대로 복사한다. 부품 검사는 기존 diagnostic.py에서 첫 memory fit 이전 부분만 추출한다. 수동 NONE/CONST/COPY/parity의 Credit4회와 count refit4회, 독립 Unicode 사건 집계·문서 제외·확률·정규화 대조를 실행한다. 수동 parity는 구현 확인용이며 학습 성공으로 세지 않는다.

짝수 n4/n6 목표 위치를 원문 생성기, 별도 Unicode parser, 생산 walk로 대조한다. C1/C2의 local0 count0과 목표 local0을 확인한다. B=0..256의 가능한 총지원에 대해 빈 목표 count의 child 확률이 NONE 이하인지 검산한다. 이 열거가 모든 memory 프로그램의 실행 검사는 아니다. 모든 분할에 대한 결론은 PROOF.md의 비음수 정수 빈도 논증에서 나온다. LOPO 부모와 전체 부모를 구분한다.

양성 대조: 금지된 현재 데이터 가정을 명시적으로 제거한 수동 child count에서 목표 확률 증가가 가능한지 확인한다. 이 fixture는 새 후보 성능이 아니며 양성 데이터를 학습에 추가하지 않는다.

관문: 빈도 일치, 확률 오차<=1e-12, NLL/문서 제외 Credit 오차<=1e-9 bits, 네 수동 결합군의 한글+비한글/EOS 질량 오차<=1e-12. count 불일치와 eligibility 오류는 거절되어야 한다. C1/C2 짝수 목표 위치의 상태는 전부0이어야 한다.

자식15초, 감시 포함20초, 부모+자식 sampled working set128MiB, thread1, log1MiB, 폴더 산출물8MiB, 한 번만 실행한다. 0.05초 표본 계측은 순간 최대 메모리의 증명이 아니다. 계산 시간과 구현·레드팀·문서 시간을 구분하며 후자는 미측정이다. 메모리·시간·로그·산출물 상한, 예외, 해시 변경이면 종료하고 자동 재실행하지 않는다.

통과 시 기존 fixed-local subdivision 품질 계약을 `MECHANISM_REFUTED_IN_FIXED_PARENT_SUPPORT_SCOPE`로 실행 전 종료한다. 학습 품질 실패라고 쓰지 않는다. 다음 후보는 지속 상태 학습과 local을 넘어 공유되는 출력 반응을 결합하되, B86/B87/B139/B142와의 차이·강한 대조·전체 원문 Credit를 별도 계약에 명시해야 한다. 부품 실패 시 구현 불일치로 보존하고 품질 판단을 보류한다. 어떤 결과도 자연어 실행 허가나 단계② 완료로 승격하지 않는다.
