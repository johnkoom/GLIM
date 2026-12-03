# B122 중단 후 부분 산출물 감사

본 실행 WATCH_01이30초 시간 상한에서 중단됐다. 원래 명세의 완성 MODEL/RESULT/PREDICTIONS를 전제로 한 audit.py는 실행하지 않는다. 중단한 학습·CONF·B 채점을 다시 시작하지 않는다.

남은 원래 감사 자식 예산 안에서 새 partial_audit.py를 한 번 실행한다. 입력은39파일 원래LOCK, WATCH/START 기록, 이미 생성된 predicate binary와 파일 목록뿐이다. TRAIN_ROWS·문서·모델 확률은 새로 읽지 않는다. 원래 잠금의 hash를 검산하기 위해 corpus 파일의 bytes를 읽는 것은 학습·채점이나 내용 해석이 아니다.

확인할 것은 잠금 불변성, TIME_LIMIT, 부분40/8byte 조건의128bit 저장 형식·source폭·2literal 제한, 완성 모델/동결/평가 파일 없음이다. 기록된 파일 생성·수정 시각은 파일 구간 추정용이며 CPU 프로파일이나 단계별 정확 수행 시간으로 쓰지 않는다. 부분 predicate는 채택 확정·전체 성능·native 우위 증거가 아니다.

원래 본30초는 소진됐으며 재실행0. 전체60초·감사30초·256MiB·64MiB 한도 유지. 결과는 INCONCLUSIVE/SEARCH_CAP. 이후의 알고리즘 성능 검증은 이번 실행 결과가 아니다. 원래 코드·실패 기록·부분 파일은 보존한다.
