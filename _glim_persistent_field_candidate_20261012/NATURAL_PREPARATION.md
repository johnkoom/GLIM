# 문서 제외 입력과 강한 고정 기억 대조

PREPARED_NOT_RUN. natural_inputs/fixed_read 소스만 추가했다. 기존 자연자료 읽기·모델 적합·예측 채점0이다. 부품 검산의 완료를 자연 실행 승인으로 승계하지 않는다.

natural_inputs.prepare_training은 전체 학습 문서의 기존5층 부모 count를 만들고, 각 문서 count를 빼 해당 문서의R/H/C/CV를 계산한다. 종성 관계 count도 전체에서 해당 문서를 뺀다. route count의 관측 위치는 B114의 고정 부품과 같은 현재 어절 내 한글→한글 후속이다. 이를 새로운 자연 관계 발견으로 표현하지 않는다. 바꾸는 부분은 그 관계를 어떤 과거 관측에서 유지/교체해서 호출할지 학습하는 부분이다.

Read/Write에 target source 역할을 전달하지 않는다. 현재 관측의 종성값은 Write의 LOAD 목적지로 사용하고 Read는 과거 상태만 사용한다. 강한 대조의 source ID는 현재 출력 이전의 현재 어절 마지막 한글 또는 문서에서 마지막으로 관측한 한글의 종성이다. 이 ID는 부모 state/history에서 target 관측 전에 만든다. 두 대조는 primary와 같은 실제 종성 관계표/부모 및127계수 Read를 적합할 수 있다. primary의190개 Write 학습 자유도가 추가되는 차이는 보고해야 한다.

fixed_read.FixedSourceObjective는 이 결정적인 과거 source에 대해 rho만 학습한다. 기존 FIXED .5 혼합보다 강한 적응 Read 대조다. 단순 고정 eta 대조는 기존 Objective(learn_write=False,fixed_eta=...)를 사용할 수 있다. 미사용 Write 계수는0으로 유지해야 한다. 여러 eta를 확인 문서에서 고르지 않는다.

문서별 준비 결과는 records와 두 고정 source열이다. current/last metadata는 대조에만 사용하고 primary record의 관측 atom·종성·부모점확률·29route에는 역할 정답이 없다. 부모/route가 문서를 제외했다는 것과 controller의독립평가를 구분한다. controller는 학습 문서 전체를 사용하므로 독립확인 문서와 단어군은 따로 동결해야 한다.

실제 구조/섞은 구조 대조에서는 부모 namespace와원문 R을 같게 유지해야 한다. route의 source/target 그룹과 controller code를 바꾸더라도 부모 자체까지 함께 바꿔 정보를 교란하면 안 된다. 독립 JAMO는 별도 구현/학습과 효과적 용량 차이 보고가 필요하다. 이 대조의 실행 코드·계약은 아직 없다.

현재 준비되지 않은 부분은 optimizer·동결/reload·전체 원문 score·문서 재표집·독립입력검산·총비용 watch/자연 실행 계약이다. 이후 자연 실행 전에 코드·자료·변경·강한 대조·효과문턱·노출상태·시간/메모리/검색범위와 종료조건을 고정해야 한다. 아직 요청할 수 있는 완성 실행판이 아니다.

①100%(4/4),②83%(5/6),③~⑥0%·대기. 새 자연 품질·구조·총비용 증거 없음.
