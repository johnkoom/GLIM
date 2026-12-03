**공통 조건 생략 실행기 / 2026-09-21 / 실행 전 계약**

직전 '공통 조건을 한 번 판정하고 관계별 후속분포를 보존하는 실행기' 제안에 사용자 ㄱㄱ. 기존 자연문장 모델의 추론 부품을 구현·검증·계측한다. glim-experiment/GLIM_DEFAULT_GOAL 최신본 hash 유지. 새 학습·새 평가·GPU·외부모델·유료API 없음.

입력: 9/19 context_routes WARM_STATE와 MODEL_LOCK의 동결 TRUE모델·warm_choice. 과거 TEST.jsonl 17문서·16,573사건은 재사용 cost fixture이며 새 held-out 아님. 모든 방식이 같은 WARM 통계와 선택을 사용하고 관측후 갱신하지 않는다. frozen 참조확률을 비교할 뿐 기존 prequential BPC를 재현했다고 주장하지 않는다. 별도 회귀검증은 과거 문서별 선택과 BANK_TRACE/PREDICTIONS로 수행한다.

변경: Read의 gate/후보 분기주소 계산만. State/Write/Credit/관계별 공동 출력/합법 출력 그대로. 원래64후보 온라인학습을 단일후보 추론으로 바꾸어 얻는 속도를 컴파일 이득으로 계산하지 않는다. 모든 속도 비교군은 이미 선택된 후보 하나만 읽는다.

방식: TRUE_DIRECT은 원래 canonical58에서 gate2+선택후보2비트 추출. TRUE_COMPILED은 합법11,172음절 전수로 gate 값에서 후보 비트가 확정되는지 증명하고 필요 비트만 읽는다. TOKEN_DIRECT은 Unicode ID로 동일 조건의 bytearray 진리표를 조회한다. TOKEN_COMPILED은 같은 포함관계 컴파일을 적용한다. SHUFFLE_COMPILED은 원래58코드 치환을 같은 TRUE 조건 의미로 복원한 뒤 같은 계획을 실행한다. TOKEN/SHUFFLE은 동정보 구현 대조이며 별도 학습효과 비교가 아니다.

compiler는 주어진4선택으로 결정되는 작은 계획만 만든다. 신뢰도와 출력 통계는 합치지 않는다. 전체 후보bank와 BASE도 공통 상태에 남긴다. 미관측 한글에도 성립하는 포함관계만 허용, 비한글은 BASE로 fallback. 복원코드북·lookup·계획·변환 비용을 회계한다. 기존 codebook을 배포 artifact로 로드하는 조건이며 encoder를 학습해 만드는 비용은 대상 아님.

검증: 한글11,172개와 모든 사용 조건의 진리표/함의 검증, 길이/경계/비한글 포함 모든 frozen fixture 확률 비교 최대1e-12. 독립 정규화 식으로 WARM 확률 재검산. 과거 문서별선택을 재컴파일해 원래주소·bank trace 선택 확률13,676개(양 표현 중 이번TRUE6,838개를새실행기에맞춰검사) 일치. SHUFFLE비교는TRUE조건복원임을 유지. 부모 원본·목표·encoder 해시 불변. 모델 품질 변화 없음.

계측: 모든 방식 별로 공통 JSON/상태 읽기·준비, 표현 및 compiler 준비, 원문 부호화, 실제 후보선택+관계확률 읽기 구간 분리. 1회워밍업+7회 전방법순서를seed20260921로섞고 median/min/max 보존. 따뜻한 read와 준비포함1회전체를별도판정. 비트 추출수로 wall time을 대체하지 않는다. 모든 방식을 같은Python 단일 프로세스로 실행, native SIMD/GPU성능 아님. Python공유참조dedup deep size로 공통상태/코덱계획/fixture별추정, peak는외부실측. 전력미측정.

문턱: 정확성선행. TRUE_COMPILED가 TRUE_DIRECT보다 warm read 및 준비포함total 각각10%이상 빨라야 이번컴파일동총작업양성. GLIM고유비용양성은 동일기준 TOKEN_DIRECT/TOKEN_COMPILED/SHUFFLE_COMPILED 최강대조보다10%이상 빠르고 전체추정resident상태(공통+코덱/계획+입력)의증가가없을때만. 둘다구별해보고. 어느쪽이든본범위부품판정, 자연예측품질/Transformer초과로승격안함.

예산: 주실행120초/256MiB,독립감사60초/256MiB,수정포함누적child240초. 17문서·동결1상태·5방법·8라운드만. 후보/seed/자료크기확대없음. 오류는기록후수정하되원본결과덮어쓰기금지. 신규폴더/결과보고서만변경. 시작전Python실행없음 확인. 완료후①100%,②83%,③~⑥0% 대기 유지.
