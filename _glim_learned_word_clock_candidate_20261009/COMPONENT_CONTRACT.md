# 경계 전이 부품 검사

활성 GOAL의 작은 CPU 부품 진단이다. 변화한 코드의 어절 경계·빈 chunk·비한글 혼입·EOS 처리, 관측 전 상태, 최근 두 chunk 절단 및 명시된 row eligibility를 확인한다. 기존 봉인 학습기나 종료된 자연 실험을 재개하지 않는다.

입력은 기존 동결 CODEC.json과 지정한 작은 Unicode 문자열뿐이다. 자연 원문·parent parameter·통계장부는 읽지 않는다. fit·Credit·shortlist·refit·frozen_loss·확률 질의·새 점수는0이다. core.walk·정수 전이와 row 계약 검사만 실행한다.

64개 전이표, RECURRENT/ONE_STEP/TWO_STEP, TRUE와JAMO 각3개 지정 비트,7개 지정 문자열을 검사한다. 독립 문자열 파서는 prefix와 완성 chunk를 만들고, 전체 event prefix를 q0에서 다시 계산한다. 생산 코드의 incremental state나 encoding을 정답으로 재사용하지 않는다.

native58 각비트와같은정보의JAMO decode+fieldmembership이11172개 합법 한글에서 같은 predicate를 만드는지도 검사한다. 품질 우위나 시간 비교로 사용하지 않는다. 이전 prefix만 바꾼 상태차이 예제는 수학적 가능성 검사다. 학습이 그 표를 찾았거나 자연 문맥의 장기 의미를 보존했다는 증거가 아니다.

CPU library thread1, 자식10초, 감시 포함총15초, 부모+자식 샘플 working set128MiB, 출력2MiB, 각1회다.0.05초 간격 샘플이라 순간 최고 메모리의 상한 증명은 아니다. 상한·source hash 불일치·구현 오류이면 중단하고 보존한다. 자동 재실행은 없다.

정적 source 검사0.0351084초는 별도 준비 비용이다. 보고·레드팀 시간은 미측정이다. 자연어 실행 계약·새 자료·GPU 권한은 이 검사가 아니다.
