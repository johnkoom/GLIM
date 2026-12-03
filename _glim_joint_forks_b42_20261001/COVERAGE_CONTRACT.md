# B42 본 실행 뒤 TRUE joint 후보 coverage

2026-10-01. Main NO_GAIN_IN_SCOPE와 전체 독립 PASS 뒤 보강하는 읽기 진단이다. 최초 모델당24 shortlist의 정책·MODEL/RESULT/INNER_SELECTION/계수 추정·CAL/DEV 점수를 유지한다. 추가 모델을 선택하거나 자연 실행을 다시 하지 않는다.

질문: 이미 등록된 TRUE1,190조건의 적격joint47,120규칙 중 고정 innerFIT 계수 그대로 innerSELECT에서 원래 비용을 넘는 규칙이 shortlist 밖에 있는가? joint exact gain은 같은 전체 target의 경로 logratio 합이므로 Fork별 exact SELECT 절약량을 합쳐 정확히 계산할 수 있다. 복합계수는원래one-Newton·clip±1이며 SELECT에서 재최적화하지 않는다.

기존 frozen TABLES_INNER/pool/분할/원문/TRUE registry/지원min512/합집합group/계수전체비용을 그대로 읽고 모든joint의 원래 rank와 일치 여부를 확인한다. 양성이 나와도 원래MODEL을변경하거나새BPC로채택하지않는다. 이는현선택기의coverage 진단이며효능확정아니다. SHUFFLE/TOKEN/JAMO전체나모든계수최적해의전수검사로확대하지않는다.

원래120초 묶음의 남은53.666244초 안에서 main20초+독립audit20초(실패 포함)·512MiB·thread1로진행한다. CODE/계약/입력/원래MODEL/RESULT/AUDIT/rank를별도LOCK에고정한다. 한도에 닿으면 종료·보존한다. 독립Counter/string에서 moment/계수/가지별gain/joint지원·cost·score를검산하고 hash 불변을확인한다. CAL/DEV점수와최종HOLDOUT은 새로계산하지않는다.
