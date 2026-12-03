# 자연 개발 실행 계약 — 별도 승인 대기

실행되지 않았다. 작은 합성 부품 검증과 과거 one-shot 승인을 이 실행의 승인으로 재사용하지 않는다.

질문: 현재 단어의 마지막 최대4글자 C/V/T 부분관계를 공유하는12계수를 전체 원문 Credit로 배우면 고정 종성 조건 chain과 단순 한글 질량/직전위치 대조를 넘는가? 임베딩은 없다. 관계 역할은 사전 제공이며 자동 의미역 발견이라고 하지 않는다. 최근 구현은 B114의 강한 FIXED를 대조로 재사용하고 B142의 학습이 FIXED에 진 실패를 피해 기존보다 넓은 source 위치를 함께 정규화한다. 이 변경이 유용한지는 이 실행으로 판별한다.

입력: 기존 노출 `_glim_natural_transport_b71_20261003/TRAIN_ROWS.npz`, SHA256 `6e2d3d4eee6113afc12bc756a5811d3ea2d68f765dee2190d464d2791d7e543f`. FIT A13=20694기호, CHECK B13=24040기호. ID 집합은 run.py에 고정했다. 새 자료/미노출 보호 평가/GPU/유료/외부 pretrained/봉인 재개 없음. 기존 codec을 재사용한다. 현재 GOAL은 GLIM_DEFAULT_GOAL.md이며 watchdog START가 그 hash도 고정한다.

학습: NATIVE12/JAMO12/SHUFFLE12/LAST3/HAN1 각각1회 총5회. 각 FIT문서를 제외한 R에서 전체 원문 loss를 사용한다. FIT 뒤 전체 A 부모/FIXED count/계수/codec/입력을 동결해 B를 채점한다. ridge1/bound2/zero, 최대200갱신/40backtrack, 종료gap1e-7, 채택 인증gap1e-5를 유지한다. SHUFFLE seed20261011 하나이며 사후 탐색 없음. JAMO는 동일 정보 산술 partition 대조다. 모든 fit diagnostics/model을 관문 전에 보존한다.

품질: 전체 원문/공백/비한글/새 출력/EOS를 포함한다. NATIVE가 R/FIXED/LAST/HAN/SHUFFLE 각각보다0.002BPC 이상 좋고, 문서 재표집2000회 seed20261012에서 최강 대조 이득2.5% 하한>0이면 개발 LIMITED_SIGNAL이다. JAMO에 대해서는 예측 동일성(행bit최대차이1e-9)과 같은정보 계산을 확인한다. 같은 예측의 JAMO를 품질 승리 상대에 넣지 않는다. 보호·미노출 문서/단어군 검증이나 최종 LM/Transformer 승리는 별도다.

자원: CPU child1, 각 BLAS thread1, 총wall600초(수입/준비/학습/저장/reload/조회/audit 포함), 최대 관측 child working set512MiB, 산출물64MiB, log8MiB. fit5회, 단일 후보/단일seed, 한번/자동 재실행 없음. 준비·변환·문서제외부모·색인·fit·저장/reload/query/audit의 시간과 child peak/산출물bytes를 보고한다. 같은 정보의 강한 최적화 자모/정수 실행기 비용 비교/전력은 아직 없으므로 비용 우위라고 하지 않는다. 현재 JAMO는 enum이므로 시간 상한 위험이 있고 이를 숨기지 않는다.

종료/다음 행동: 인증·동결·원문정렬·JAMO 동일성 실패는 IMPLEMENTATION_MISMATCH 또는 INCONCLUSIVE다. 시간/메모리/저장 상한이면 INCONCLUSIVE이며 자동 확대/재실행하지 않는다. 정상 완료 후 품질 문턱 미달이면 NO_GAIN_IN_SCOPE로 후보를 종료하고 같은관계/seed/ridge의 작은 수리로 재개하지 않는다. 개발 통과면 동결된 후보의 미노출 문서·단어군 및 강한 실행 비용 비교 계약으로 이동한다. 어느 경우도 stage②완료/전체GOAL완료로 승격하지 않는다.

실행 명령(승인 후에만): `python development_watch.py --approved-development`. output `_glim_joint_relations_natural_development_20261011`을 새로 만들며 기존 output이 있으면 중단한다. run.py의 별도 development 경로는 합성 진단에서 실행되지 않았다.
