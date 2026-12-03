# B76: source 어절의 내부 필드 프로그램과 자연 전이

LM 이점 경로: 관측한 어절 변환의 공통 내부 필드 → 단어 주소마다 별도 암기하지 않는 실행 규칙 → 처음 보는 어근의 완성 어절 확률 → 문맥별 source/program/NONE 선택. 단순 COPY나 상수 접미사 표를 새 발명으로 주장하지 않는다. 원문에서 관계를 고르는 단계② 개발 후보이며 전체 LM·구조 소유권·Transformer 초과를 대신하지 않는다.

## 이 묶음의 순서 및 중단 조건

기존 노출 B71 TRAIN 26개와 EVAL 25개 분할을 유지한다. 먼저 TRAIN-only의 값싼 실행 가능성 검사를 한다. TRAIN에서 아래 규칙이 하나도 발견되지 않으면 즉시 `INPUT_INVALID_IN_FIXED_PROGRAM_LANGUAGE`로 닫고 EVAL 원문·예측을 실행하지 않는다. 양성이면 같은 묶음의 남은 예산에서 source/program/NONE의 전체 어절+종료 우도 선택 계약과 실행기를 구체화한 후 평가한다. 아직 없는 학습기를 구현했다고 표시하지 않는다. 입력 검사만의 양성을 성과로 남기고 다른 입력 검사를 반복하는 운영을 하지 않는다.

## 동결한 후보 언어

문자열은 forms를 줄바꿈으로 결합하고 문서마다 history를 리셋한다. 각 whitespace 전까지의 완성 chunk를 원문 offset과 함께 유지한다. ASCII 외 공백·비한글·문장부호를 버리지 않는다. chunk 전체가 현대 한글인 경우에만 source history에 넣는다. 첫 관측 직전 history의 최근 8개에서 source를 선택한다. source는 길이가 같고 정확히 한 음절이 다른 target 어절을 갖는 TRAIN 관측쌍으로부터 발견한다.

변경 음절은 끝에서 1번째 또는 2번째이며 그 이전에 최소 2개의 그대로 보존한 음절이 있다. 해당 음절의 CHO/JUNG/JONG 중 1~2필드만 guard(before)→after로 바꾸며 다른 필드와 모든 다른 음절은 유지한다. 3필드 전체를 상수 글자로 교체하는 것은 이 언어의 규칙이 아니다. field 값을 실행어 fragment의 mask/OR로 실제 치환해 inverse가 합법 음절임을 확인한다.

후보 key=(끝에서 위치, 변경 필드, before 값, after 값). TRAIN에서 서로 다른 보존 prefix 3개 이상·문서 2개 이상·원래 변경 음절의 서로 다른 완성 glyph 2개 이상을 갖는 규칙만 다음 학습기에 제공한다. 마지막 조건은 일부 필드의 재사용과 특정 한 글자 치환을 구별하는 입력 조건이다. 하나라도 탈락하면 그 이유와 수를 공개한다. 문턱은 결과를 보고 바꾸지 않는다. 최대 raw 512 후보; 초과하면 범위를 늘리거나 top-k를 사후 선택하지 않고 중단한다.

기본 연산과 guard 언어는 사람이 제공했고 학습할 것은 프로그램·적용 조건·source·호출이다. 이 후보는 일반 의미관계 전체가 아닌 한 음절 내부 형태변형의 좁은 전이 경로다. 9/19 자동 변수 발견 및 B1/B2 조사 호출과 비교하여 이 연결의 실제 차이만 주장한다.

## 비교와 검증

이번 첫 TRAIN gate는 canonical 구조와 raw Unicode 독립 참조로 모든 관측쌍·후보·지지 prefix/문서/glyph를 전수 대조한다. 전체 11,172 음절에서 native↔Unicode 역할 일치와 합법 조립도 확인한다. 이것은 품질·구조 소유권 대조를 대신하지 않는다.

gate 통과 뒤 사용할 예측기는 정답 전에 source×program을 생성하고, BASE와 완성 어절 및 경계의 정규화 우도로 선택한다. 중복 생성 출력의 질량을 합산하고 invalid action은 BASE로 복귀한다. 학습하지 않은 어근, negative/비한글 위치의 거짓 호출 비용을 포함한다. COPY, 동일 문자 전체 치환, matched JAMO 및 TRAIN 빈도 동일집단 SHUFFLE을 분리한다. 이 부분의 구체 확률/학습/고정 비용 계약이 없으면 예측을 먼저 실행하지 않는다. 이 계약에서 품질 PASS를 미리 정의하거나 gate 양성을 단계 완료로 바꾸지 않는다.

## 입력·자원

`_glim_natural_source_b25_20261001/FIT.jsonl`의 B71 REGISTRY TRAIN indices만 현재 TRAIN gate가 접근한다. B25 다른 문서 및 보호 CAL/TEST/HOLDOUT, 새 corpus, 외부 모델, GPU는 사용하지 않는다. 기존 code/결과는 불변. 신규 폴더에 source/LOCK/RESULT/AUDIT와 모든 실패를 남긴다.

child 누적 최대120초·512MiB·thread1. gate 최대20초, 독립 gate audit 최대20초, 양성일 때 후속 learner 준비·smoke/main/audit 총 잔여80초. 모든 실패·수정·재실행도 누적한다. 양성 준비가 아직 미완성이면 완료되지 않은 상태로 보고한다. scope 또는 문턱을 자동 확대하지 않는다.

①100%(4/4),②83%(5/6)현재 체크리스트,③~⑥0%대기,목표0%,goal활성. 순차 기준 변경 없음.
