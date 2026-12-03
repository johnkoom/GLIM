# 행별 구간 학습기 수정 검증

이번 변경은 전체 cell 배열 반복 검색을 행별 연속 구간 slice로 바꾸는 실행기 수정이다. 원래 CertifiedObjective와 Objective 및 모든 과거 결과는 보존한다. 관계/regularization/bounds/초기값/종료/line search는 변경하지 않는다. 한글 비트의 원리를 새로 발명했다거나 quality를 개선했다고 주장하지 않는다. 실제 원문 Credit 연결의 비용 병목을 제거하는 준비다.

수치 진단은 균등125개 추상 signature cell을 가진32/256/1024행, coefficient zero/교대±0.25 두 점이다. 이것은 자연어나 실제 한글 partition 성능이 아니다. 같은 objective/gradient/Hessian을 비교한다. 각 규모에서 교대점 derivative3회씩 두 실행기를 번갈아 측정하고 prepare/offset bytes까지 기록한다. 고정 seed나 hyperparameter 탐색은 없다.

학습 비교는 기존72 weighted math events의 같은 입력을 사용해 원래/새 solver 각1회, 총fit2회다. 동결 데이터 준비 AST만 실행하고 과거 check/fit을 실행하지 않는다. 학습/iteration 결과를 관문 전에 저장한다. 수치 일치와 동일 certificate/계수를 확인한다. 변환·준비 포함 국소 비용만이며 전체 자연 LM 비용/Transformer 우위가 아니다.

CPU child1, 30초/256MiB, artifact8MiB/log2MiB, 한번/자동재실행 없음. 실패는 수치/구현/상한으로 보존한다. 통과하면 stream 대조 학습기에 연결하고 실제 자연 개발 실행 계약을 완성한다. 자연 원문/count/parent는 사용하지 않는다. codec을 읽는72-event 고정 math 준비가 저장 PARENT를 로딩한다면 그 입력은 기존 동결 부모 읽기이며 자연 학습/평가가 아니다. 단계100/83/0/0/0/0 유지.
