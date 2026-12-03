# B92 계측 구현 수리

첫 profile_old.py의 base.cost_parent()는 각 record에서 고정 B77 모델/lookup, Unicode 전체 경계표, 동결 B91 theta를 다시 읽었다. B91 core.cache()는 이를 setup에서 한 번 만들므로 첫 parent 계측은 원본 비용을 재현하지 못했다. WATCH01 TIME_LIMIT 10.0180506초와 기존 코드/LOCK/PROFILE_GENERATION.prof를 보존한다. 생성 profile은 이 오류 함수 호출 전 완성된 별도 계측이다.

base_v2.QueryReader는 고정 setup을 생성자에 한 번 두며, 같은 R mass·rest·모든 feature theta·관측 target Q 수식을 유지한다. profile_v2는 동일 고정 TRAIN trace를 사용한다. trace/모델/규칙/문턱/과학 계약 변경, 재학습, EVAL 실행이 아니다. 원래 60초 누적·main45초·audit15초 한도에서 실패 시간도 포함한다.
