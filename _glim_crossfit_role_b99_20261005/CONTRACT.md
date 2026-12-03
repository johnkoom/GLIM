# B99 후보 — FIT 문서 제외 부모 아래의 실제 호출·재료 학습

상태: **실행 전 계약 고정. B99 전용 구현·감사·watchdog 준비 완료, 실행 전**. B98 결과/감사는 불변 입력으로 계승하며 노브 탐색을 하지 않는다.

LM 장점: canonical 비트로 합법 조립한 가변 출력의 관계 선택이 새로운 문서의 원문 예측에 실제로 추가 이득을 내도록 Credit을 전달한다. 경로는 history 후보 → FIT에서 문서 제외 R로 정답 책임 → 동일 가족/선택 학습 → 모델 동결 → 기존 개발 DIAG의 전체 원문 품질 및 선택 대조다. 책임량 증가나 FIT 개선만으로 목표 달성을 선언하지 않는다.

## 한 가지 변경과 고정

B97의 프로그램2072/COPY8/NONE/전체BANK/history-only 후보/FIT13·DIAG13/D/모델 표현·설정/초기분포/벌점/학습법을 그대로 유지한다. **FIT 부모 actualtarget logprob만 B98의 검산된 문서 제외 R_LODO로 교체**한다. DIAG는 원래 FIT13 R·D다. 문서 제외 후보를 현재 target에 맞춰 골라 생성하지 않는다.

학습 R은 각문서의 다른 FIT12로 구성했지만 D는 FIT13이고, DIAG R은 FIT13이다. 그러므로 FIT R 경로의 crossfit이며 전체 모델의 엄격한 OOF 또는 독립 최종 시험이 아니다. 학습량·부모 분포 변화가 함께 있다. 새로운 자료/EVAL/B93 재평가/GPU/teacher/유료/봉인해제0이다.

## 실제 학습 arms와 인증

B97 동일 GATE_ONLY / GATE_SHARED / GATE_FIXED / COPY_ONLY / GATE_FROZEN_B96 다섯 모델을 FIT_LODO에서 학습한다. GATE_FROZEN_B96의 내부 분포는 동일 B96 FIT학습 선택을 고정하며 gate만 새로 학습한다. centered 내부 호출점수 벌점과 가족 gate 벌점 λ1을 유지한다. 초기·maxiter80/maxfun250/maxls30/gtol.0005/ftol1e−12도 유지한다. 최종 rawgradient≤.001 국소 인증, 전역 최적 보증 없음.

모든 callback/최종 모델을 assertion 전에 저장한다. 한 모델이라도 미인증이면 결과는 INCONCLUSIVE_OPTIMIZATION으로 보존하고 DIAG 품질을 채점하지 않는다. 설정이나 최적화 회수를 DIAG를 보고 고르지 않는다. B97 solver의 objective/spec은 재사용할 수 있지만 callback/writer는 B99 전용으로 구현해 B97 불변 파일을 수정하지 않는다.

## 품질과 선택 효과의 분리

모든 모델을 FIT에서 동결한 뒤 DIAG 전체 글자·경계·비한글·미등록·EOS에서 평가한다. primary는 GATE_SHARED다. R/COPY_ONLY/GATE_ONLY/GATE_FIXED/GATE_FROZEN_B96의 동일 조건 대조를 유지한다.

추가로 새 GATE_SHARED의 gate/COPY를 그대로 고정하고 GEN 내부만 균등으로 바꾼 UNIFORM_GEN_INTERVENTION을 사전 대조로 계산한다. 이는 결과 후 선택한 새 학습 arm이 아니며 GEN 내부 선택의 증분을 분리한다. derived분포의 최적 성능 비교가 아니다.

LIMITED_SELECTION_GAIN은 primary가 위 여섯 대조 모두에서 전체 손실 ≥1bit 감소, 문서bootstrap1000/seed9901 95%하한>0을 만족할 때다. 비복사 생성 가능 표본≥20행/5문서도 필요하다. 표본 충분·관문 실패는 NO_GAIN_IN_CROSSFIT_ROLE_SCOPE다. 모든 대조·문서 차이·generated층/나머지층·유효GEN질량·matching/invalid책임을 보존한다. gate만 보정된 결과를 관계 선택 성공으로 바꾸지 않는다.

같은 DIAG는 이미 노출된 내부 개발 자료라 양성도 제한적 신호다. 독립 일반화/TRUE-SHUFFLE-TOKEN 구조 기여/총비용/Transformer 초과는 별도 단계다. 기존 B97 점수는 같은자료 참고값이며 독립 반복실험으로 부르지 않는다.

## 자원과 감사

CPU child 누적60초/512MiB/thread1(main40+audit20), 실패 포함. 계약·코드·입력hash를 실행 전에 고정하고 모든 모델과 결과hash를 감사 전에 고정한다. 시간 초과/미수렴이면 원본·체크포인트를 보존하고 승인된 같은 누적 범위의 구현 오류 수리만 허용한다. 새 문법·λ·seed/DIAG 노브 반복0이다.

감사는 동결 입력·R_LODO/원래R·D 사용 구분, 실제 모든FIT 데이터미분 독립 계산 및 gate/내부 표본FD, 동일분포 복원·invalid/중복·정규화, 인증과 freeze 순서, 전체DIAG 점수·CI·관문을 검사한다. B98의 부모 전수감사를 immutable hash로 계승하며 부모를 다시 발견하지 않는다.

①100%(4/4),②83%(5/6),③~⑥0%대기,목표0%·원래 goal 유지. 실제 선택 품질 관문을 넘지 않은 설계를 단계 진척으로 세지 않는다.
