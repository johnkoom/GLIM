# COPY 관계의 출력 구별 가능성

이전 goal turn은 실제 필드 운반 부품을 구현·검산하여 PROGRESS다. 다만 가까운 B70 계보를 빠뜨렸다. B70 원문을 읽었고 비가역 수송 자체는 이미 구현돼 있었다. 이전 원본·판정은 보존하고 후속 보고에 정정한다.

질문: 임베딩 없는 COPY subset 프로그램을 고르는 학습기가, 현재 n3 학습과 n4~7 합성의 두 관계 정답을 표현할 수 있는가? 표현력이 없으면 Credit/선택기 적합을 하지 않는다. 새로운 자연 자료나 쉬운 별도 COPY 과제로 교체하지 않는다.

고정 입력은 이미 노출된 TRAIN_ROWS, FROZEN_MODELS local counts, POSITIVE_ROWS와target_offsets, 기존 CODEC와transport 부품이다. target_offsets는 진단 위치 선정에만 사용하며 학습0회다. 변경하지 않는 donor는 기존 local 부모 C분포×균등 V/T다. 앵커는 목표 직전 두 완료 한글 어절의 마지막 글자다. 선택기가 전체 과거 또는 학습된 지속 parity를 조건으로 subset/anchor를 골라도 출력 연산은 이 두 앵커의 COPY만이다. 이전 문서/에피소드의 정답 글자를 추가 anchor로 제공하거나 새 literal 출력/치환표/상태를 추가하지 않는다.

근거: 부모는 C1=C2이고, 두 앵커는 C0다. COPY C는 C1/C2 모두0으로 만들고, COPY하지 않은 C에서는 둘을 유지한다. V/T COPY는 C1/C2를 구분하지 않는다. 따라서 모든 프로그램이 C1↔C2 교환과 가환하며 동일 V/T의 두 출력 확률은 같다. 양수 residual 및 어떤 convex mixture도 대칭을 유지한다. 이런 선택기가 parity에 따라 달라져도 두 정답의 상대확률을 바꿀 수 없다.

검증은 생산 bitfield 원상 조회와 별도 정수 C/V/T 원상 집계로 한다. 2 local×2 anchor×8subset의 C1/C2 비교와 학습 모든 C1/C2 관측의 직전 anchor C0, 기존 검증240target의 두 앵커 C0를 확인한다. 추가 출력 조건으로 V0/T0를 사용한다. 같지 않으면 증명 기각/구현불일치로 종료한다. 확인되면 NO_TARGET_RELATION_DISCRIMINATION_IN_FIXED_COPY_SCOPE로 이 후보의 parity 학습을 실행 전에 기각한다.

적합·탐색0회. child1회, wall20초, 자식 working set128MiB, 결과/로그2MiB, artifact8MiB. 코드/계약과 모든 입력 SHA256을 START에 사전 고정하고 자식이 같은 해시인지 검증한다. cap/오류 후 자동 재실행0. 작성·보고·watcher 공간·전력 미측정.

성공은 불가능한 학습 실행을 피하는 범위의 증거다. COPY 전체·비가역 수송 전체·GLIM 전체 불가능성은 아니다. 다음 후보에는 복사만으로 생기지 않는 출력 필드 관계의 학습이 필요하다. 그 연산이 기존 B70/B87/B111/CFOR의 작은 수리와 다른지 먼저 대조한다. 이번 증명만으로 새 자연어·GPU·봉인 해제 승인은 없다.

①100%(4/4), ②83%(5/6), ③~⑥0% 대기. 자연어 관계 발견→동결 원문 이득→미노출 단어군/문서 재현이 남았다.
