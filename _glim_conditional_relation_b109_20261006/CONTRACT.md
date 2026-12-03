# B109 문맥별 관계 저장과 읽기 합성 부품 계약

사용자의 전체 GOAL 계속 요청에 따라 앞서 정한 작은 합성 부품 구현·실행·감사를 진행한다. 새 자연 학습, 새 말뭉치, 보호 평가, B93 EVAL 재실행, GPU·유료·외부 모델은 사용하지 않는다.

LM 장점 질문: 같은 단어라도 상대 문맥에 따라 후속 관계의 기억을 달리 공유하고, 정답 전의 입력 조건으로 이를 읽을 수 있는가. 실용적 품질/총비용은 이후 자연 문서 대조에서 확인하며 이번은 작동 반례 검사다.

로드맵: canonical 가역 주소와 필드 관계 → 입력에 조건부인 저장 partition → 전체 관측 후속어절·실제 경계의 공동분포 → 새 합성 입력 조회 → 이후 자연 문서 전이 → 총비용·통합 → Transformer 비교. 이번이 단계②의 남은 자연 전이 관문을 완성하지 않는다.

State: 최근 두 완료 어절 주소를 검사하는 유한 조건 트리, root/잎 후속 공동카운트, 실제 출력 주소와 경계. Write는 관측 후 카운트를 갱신하며 평가에는 사용하지 않는다. Credit은 FIT32행의 후속 공동확률 로그손실로 분기 서브트리 전체를 채택한다. 첫 분기 이득이0이어도 두 단계 전체가 이득이면 두 단계를 함께 채택할 수 있다. 합치기는 서브트리를 부모로 되돌리는 가지치기뿐이다. Compose는 동일한 이미 동결된 트리에 관측 카운트를 합치는 범위뿐이며 학습된 트리의 독립 병합은 주장하지 않는다.

Read는 현재 두 입력의 exact-word/존재/길이/각 필드값/상대 필드 등식만 계산한다. TRUE는 glim_encoder.py의 실제58비트 코드워드와 필드 마스크를 읽고, JAMO는 별도 Unicode 분해로 조건을 계산한다. 출력 주소는 두 대조에서 GLIM을 유지한다. 따라서 JAMO는 별도 조건 학습 대조이지 전체 파이프라인의 독립 코덱 비용 비교가 아니다. embedding·teacher·source/donor 출력조립은 없다.

LegalOutput: M_root는 FIT의 전체 `(후속어절, 경계)` 카운트 정규화, M_leaf=(n_leaf+64 M_root)/(N_leaf+64), Q=.5 R+.5 M_leaf. 이번 R은 사전에 제공한6개의 유한 fixture atom에 균등하고 각 모델이 같은 사건공간을 받는다. 원문형 공동 출력 검사이며 모든 Unicode의 실제 자연 R 연결은 미구현이다. 이6atom 우주를 자연 LM의 완전한 출력공간으로 부르지 않는다. 동일 출력은 카운트 합산, 사전 밖 fixture atom은 R 경로다.

양성·충돌·음성 각 FIT32/PROBE32, 총FIT96/PROBE96. 함수에 제공한 양성규칙은 초성 관계에 맞춰 제작했으므로 자연 의미발견이나 글림 고유 품질을 증명하지 않는다. CONFLICT는 초성 등식의 후속이 상대 문맥의 중성에 따라 반전하는 XOR다. NEGATIVE는 각 입력셀의 후속과 경계 분포가 동일하다. POSITIVE의 probe는 두 입력 모두 새 단어, CONFLICT의 probe는 source만 새 단어, 전종류의 source/입력쌍/문서ID는 FIT와 불겹침이다. 문서ID가 합성 식별자라는 사실을 유지한다.

LEXICAL/ABSOLUTE/RELATIVE 각각 TRUE와 별도 RELATIVE_JAMO를 FIT만으로 학습하여 종류별4arm, 총12arm. 전arm이 같은 depth5/leaves32와 깊이2 미리보기, min child2, tau64/alpha.5를 갖는다. 상대 조건 유무는 실제 후보문법 차이이므로 동일한 조건 개수 대조가 아니라 같은 상한의 부품 비교다. 조건256은 FIT에서 한번 만든 전체 pool이며 노드마다 새 조건을 발견하지 않는다. 조건 평가 split 호출의 누적 상한은 모델당100000, 전체12arm 최대1200000. 조건값은 입력에서만 발생한다. 내부 캐시도 실제peak 메모리 한도에 포함한다. 품질에 따른 조건 축소·seed/깊이/상한 수리 재실행은 없다.

저장은 모델당 compact JSON64KiB, 전12모델 최대768KiB의 상한이다. JSON에는 출력주소·경계·root/잎 카운트·조건·분기·탐색 trace·metadata를 포함한다. MODEL 파일의 pretty JSON bytes, fixture와 실행/감사 파일 bytes는 따로 보고한다. 이 바이트 상한은 같은 품질의 저장 우위를 증명하지 않는다. 모델 fit의 최종 채택 전에 전체 serialize 크기를 검사하며 초과 모델은 freeze하지 않는다.

자료/범위: 기존 root glim_encoder.py와 이 단위의 새 합성 fixture/source만 실행 입력. 실제 자연 TRAIN/EVAL/CAL/TEST/HOLDOUT 파일을 읽거나 학습하지 않는다. 모델 전체 fit와 저장 후 MODEL_FREEZE를 쓰고 그 다음 PROBE를 채점한다. PROBE 후 수정·Write·재학습은 금지한다. PROBE는 독립 자연문서 평가가 아니다.

자원: CPU1thread, stdlib만 사용. encoder import·12arm fit·모델/fixture/freeze 저장·PROBE를 main10초, 독립 Unicode/rational joint 감사10초, 모든 실패 포함 자식 총20초, peak working/private/pagefile128MiB. WATCH는 한도 실패와 stderr를 보존하고 main을 자동 재시작하지 않는다. 준비 코드 작성·문법 검사·파일 hashing의 벽시계 시간은 별도이며 전체 LM 비용으로 쓰지 않는다.

부품 관문: 양성의 새 입력 이득>0, 충돌의 새 source 이득>0, 음성에 분기 없음, MODEL 불변. 독립 raw Unicode 경로·11172음절 roundtrip/field 의미·각잎 원관측카운트·유리수6atom 정규화·missing·정답교체 경로불변·동결트리 합성·가지치기 검사를 한다. 학습기의 전역최적성/자연 전이/GLIM 고유성/전체LM 속도/Transformer 성능은 검사하지 않는다.

지난 GOAL 턴의 분류: 진행. B108 terminal WATCH와 실제 저장 FIT 점수를 확인하고 미완료 전파표를 부분 종료로 고정했다. 실행 없는 설계 자체로 성능 진전이나 완성을 세지 않는다. 이번은 실행 가능한 learner와 독립 반례 증거를 만든다. 원래 전체 목표는 활성으로 유지한다.

실행 전 코드검토 보강: JAMO 조건입력은 GLIM 주소를 encoder로 decode한 뒤 Unicode를 분해하며 encoder 독립 코덱이 아니다. Credit의 실제 학습은 분기추가뿐이고 prune은 작동API검사만 한다. missing/미관측 필드는 predicate false로 해당잎에 들어가 R과 혼합하며, 전체 R로 자동복귀하는 경로가 아니다. 이 차이를 결과에서 보존한다. AUDIT는 RESULT의root대비이득/부품checks/status를 독립 유리수계산으로 대조하고, XOR 단일root분기 이득0/깊이2전체이득/trace before-after를 검산한다. WATCH 정상종료는 실행완료이지 과학적PASS가 아니다.
