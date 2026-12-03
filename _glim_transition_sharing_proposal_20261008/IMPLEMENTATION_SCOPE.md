# 승인 후 구현·동결 범위

사용자 답변 '이 한 판만 허용'을 AUTHORIZATION.json에 보존했다. CONTRACT.md, REVIEW.md, DECISION.json의 승인 대기 표현은 당시 기록이다. 이번 권한은 합성 ALERGIA 부품 검사 한 판에만 적용한다. 다른 봉인과 자연어·GPU 금지는 유지한다.

실행 파일은 run.py, core.py, audit.py, watch.py다. 외부 입력은 공개 codec JSON과 기존 근거의 hash뿐이다. 자연 원문·외부 모델·GPU·추가 fit은 없다. Python 표준 라이브러리의 한 실행 흐름을 사용한다.

State는 prefix tree에서 학습한 정수 전이 상태다. grammar class가 다른 상태는 병합하지 않는다. Write는 관측 count 기록이다. Credit은 다음 bit 분포의 Hoeffding heuristic과 재귀 후속 충돌 검사다. Read는 count와 합법 grammar prior의 조건부 확률이다. 최상위 stochastic 병합 양쪽 지원32, alpha .05, 고정 BFS red/blue 순서를 사용한다. 강제 후속의 저지원 노드는 통계 동등성 검사를 보류한다. heuristic의 목적과 최종 원문 손실은 동일 목적식이 아니다.

학습·baseline·lookup을 전부 저장한 MODEL_FREEZE 뒤에 suffix 검사와 검사문자열을 생성한다. 공통 prefix '가 다 다' 뒤 세 suffix를 교체하며 세 bit 모델의 앞3기호 손실 불변을 검사한다. 독립 감사는 생산 모듈을 import하거나 학습을 다시 하지 않고 Unicode/codec에서 scalar frame과 prior를 재구성해 전체 검사 손실과 suffix 검사를 재생한다.

노드 배열은 count·children·grammar·parent·incoming·boundary와 미래 요약이다. 병합 중 DSU·count·children 사본과 rollback 장부가 추가 상주한다. 두 표현과 독립 감사까지 포함한 실제 최대 메모리는 watchdog으로 측정한다. Python object overhead 때문에 node100000 한도만으로256MiB 준수를 보장하지 않는다. WATCH는 working set/private/pagefile peak를 감시해 초과하면 종료한다. 신규 폴더64MiB 한도는 save에서 검사한다. run30초와 audit30초 각1회, 누적60초다. 전체 두 표현의 node100000과 pair500000을 합산한다. cap 후 재실행하지 않는다.

RESET은 매 글자 시작 분포까지 초기화하므로 순수 장거리 기억 대조가 아니다. LOOKUP은 정확 prefix 조회를 요구한다. JAMO는 같은 정보를 가지지만 state 용량·지원·유효 count가 같지 않다. 세 대조에 대한 품질 gate는 부품 채택 판단이며 구조 고유성·속도·자연어 일반화의 인과 증명이 아니다.

합법11172한글과EOS의 질량은 grammar와 각 상태의 합법 conditional bit 확률 정규화로 검산한다. 모든 상태에서11173기호를 전수 합산했다고 주장하지 않는다. 거절 병합마다 첫 변경 전 값과 rollback 뒤 값의 정확한 일치를 생산 코드가 검사하며, 독립 감사는 최종 membership·count·edge 보존을 별도로 검산한다.

연속 레드팀은 실행 전 읽기 검토에서 치명적 오류를 발견하지 못했다. 이는 실제 통과 판정이 아니다. 단계①100%(4/4),②83%(5/6),③~⑥0%대기를 유지한다.
