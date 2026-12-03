# 29상태 출력과 전체 계수 미분의 구현 준비

상태 PREPARED_NOT_RUN. memory/routes/learner 세 파일의 AST 구문 검사만 통과했다. import·fit·자연자료·품질 채점은0이다. PROPOSAL의 controller/route 미구현 표기는 초기 설계 상태이며 이번 소스 준비가 갱신한다. optimizer와 자연 입력 driver, 독립 정확성 검산, 실행 계약은 아직 없다.

routes.py는 native58 C/V/T 필드의19×21×28 가역 합법 곱을 확인하고 종성28범주별 후속 count를 복사해 C/CV/Han 총계를 만든다. 같은 현재 부모의 q/H/C/CV를 prior로 쓰는 tau64의 C→V→T 분포를 사용한다. 빈 count는R, 비한글과EOS는 모든 route가R다. 종성 source는 과거 슬롯의 범주이지 현재 출력의 정답 종성이 아니다. 부모 marginal과 table이 같은 codec/문서 제외 계약을 따르는지는 caller가 보장해야 한다. dense 정상화와 기존 B114 동치 검산은 미실행이다.

learner.py는 Read rho의127계수와 Write eta의190계수, 합317개를 함께 미분한다. 이전2관측과 현재관측의 실제58bit/status를 사용하며 문자별 embedding lookup은 없다. Read는 과거만, Write는 현재 관측 후 정보를 사용한다. 모든29상태의 확률과317방향 sensitivity를 NumPy로 함께 갱신한다. 이는 확률과 미분을 담는 수치 배열이며 배열 사용 자체를 새로운 무벡터 하드웨어 연산으로 표현하지 않는다.

최악 상태 수가 고유 문자 K²에서29로 바뀌었으므로 이 후보의 한 전체 문서 순회는 O(T*29*317) 수치 항목 계산이다. 한 sensitivity 행렬의 float64 payload는73544바이트다. 여러 임시 배열, controller, 문서, 전체 count/prior/index, parent 준비·변환·저장·reload 비용은 이 수에 포함하지 않았다. 실제 시간·전체 peak memory·전체 학습 비용은 미측정이다. 이전 슬롯 복사 모델과 품질/능력이 달라 계산량 감소를 동일 품질 효율 이득으로 주장하지 않는다.

모든 학습 문서는 마지막에 정확히 한EOS가 있어야 한다. 문서를 자르거나 중간reset하지 않는다. event/document cap은 초과 시 오류이며 성공 결과로 일부prefix를 반환하지 않는다. ridge .001을 전체 계수에 적용한다. 제공 route는 동결돼 미분하지 않는다. Read-only/fixed eta 대조를 같은 입력/차원으로 지원하지만 아직 최적화·평가하지 않았다.

다음 필요한 관문은 exact quotient, scalar 방향 미분/중앙차분과 전체317gradient, 합법 전체 출력 질량 및 target-blind 순서의 검산이다. 통과해도 자연 학습은 문서 제외 route, 강한 현재/최근/고정 source 대조, 실제 구조/섞은 구조/독립JAMO, 사전 예산·문턱·새 문서 검증 계약을 먼저 갖춰야 한다. 작은 합성 품질을 대신 목표로 삼지 않는다.

①100%(4/4),②83%(5/6),③~⑥0%·대기. 새 품질·구조·총비용 성과 없음.
