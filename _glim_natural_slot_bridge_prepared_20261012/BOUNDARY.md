# 자연어 부모와 슬롯 모듈의 연결 경계

PREPARED_NOT_RUN. 기존 파일의 정의만 읽고 adapter.py를 구현했다. 자연자료 로딩·새 학습·전체 원문 채점·GPU0. 기존 자연 실험과 합성 승인1회는 종료되어 이 소스를 실행하는 승인으로 옮기지 않는다.

재사용 부모는 indexed stream의 U/c1/c2/u/RECENT 다섯 층 count-table이다. 1112065개 합법 scalar+EOS의 uniform 지원과 층별 smoothing을 유지한다. point_and_han_mass는 현재 target의 점확률과 전체11172 한글 질량을 각각 정수 count로 계산한다. target 확률을 한글 전체 질량으로 대체하지 않는다. 옛 float scalar와 같은 유리수 smoothing 식이지만 float 구현과 bit-exact 수치 동치를 검증한 것은 아니다.

한글 scalar는 기존 native58 코덱으로 가역 치환한다. 비한글은 ('U',scalar), EOS는 별도 atom이다. 부모의 state_key/advance는 원래 scalar 문맥을 유지하고 슬롯 controller는 이전2 canonical atom 및 현재 관측을 받는다. Read는 이전 관측만 받는다. 부모 확률 계산과 슬롯 예측 후에만 부모 state와 관측 history를 전진시킨다. EOS 뒤 새 문서는 명시적으로 reset해야 한다. 전체 예측에서는 비한글과 EOS 점확률을 그대로 보존한다.

controller의 float 가중치를 그대로 Fraction으로 바꾸면 합1이 정확히 아닐 수 있다. normalized_weights는 전달된 가중치의 정확 유리수 비율을 재정규화한다. 이 정규화와 Fraction 계산 비용을 전체 비용에 포함해야 한다. 학습기의 float 경로와 자연 adapter의 수치 차이는 후속 부품 검증 대상이다. 합성 계수를 자연자료에 적합한 모델로 취급하지 않는다.

훈련 부모는 해당 문서를 제외한 tables, 동결 평가 부모는 훈련 문서만으로 만든 tables여야 한다. adapter는 table provenance를 검증하지 않으며 caller가 입력 해시·문서 제외·학습/평가 분리를 보장해야 한다. tables/namespace는 동결 계약을 따른다.

남은 핵심 경계: 기존 learner는 관측길이8·상태128 cap의 dense backward다. 온라인 forward를 붙였다고 긴 문서의 Credit 학습이 해결되지 않는다. 길이8 조각을 독립 문서처럼 학습하면 기억과 장기 책임량을 잘라 다른 문제로 바뀐다. 상태 cap을 올리는 작은 수리나 무단 truncation으로 자연어 관계 학습을 주장하지 않는다.

온라인 value_cap128은 EMPTY포함 값 수의 명시적 STOP일 뿐 성능 계약이 아니다. O(K²) 저장과 유리수 분자/분모 증가를 보존하며 pruning/beam0. 실제 자연 문서에 적용할 자원 cap·동결 컨트롤러·Credit 방법·강한 적응 Read/고정 Write·전체 원문 평가 계약은 아직 없다.

판단: 자연어의 합법 출력·가역 코드 연결은 구현 준비됐지만, 의미 있는 장기 관계를 학습하는 통합 후보는 준비되지 않았다. 다음 우선 병목은 full-document Credit과 구조 관계를 읽는 방식이다. 부모 API 재구축이나 같은 합성 fixture 튜닝은 우선하지 않는다.

①100%(4/4),②83%(5/6),③~⑥0%·대기. 새 품질·구조·총비용 증거 없음.
