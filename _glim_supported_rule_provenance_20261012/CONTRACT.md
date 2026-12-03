# 부분 지원의 정확 provenance 복원

기존 승인된 입력 검사 결과의 확인이다. 기존 SELECTION_EVENTS와 PARTIAL_SUPPORT만 읽고 같은 발견 코드를 재생한다. 자연 원문NPZ/새 문서/B행/새 후보 선택/품질 점수0. 예상 pattern길이4를 만들 수 없는 저장쌍은 코드상 제외한다. 그 외 동일 최소정렬 대안과 branch를 재생해 같은 key가 나온 event/pair/path/branch ID와 두 원문·문서ID를 저장한다.

CPUchild1,20초,128MiB,artifact4MiB, 저장된pair최대4096, 정렬경로64, optimizer0, 자동재시작0. 결과2event 및 문서0/9/13의 기존 기록과 정확 일치해야 PASS. 실패는 구현 불일치/증거 부족이며 새로운 자연 품질 실패로 해석하지 않는다. 독립 정렬 구현 검산이 아니라 동일 코드의 출처 복원이다. START 및 원본 결과 불변 유지.

다음은 복원된 실제 사례가 다음 위치의 관계 선택을 뒷받침하는지 판단한다. provenance PASS가 규칙의 예측 이득이나 자연실험 승인을 뜻하지 않는다.
