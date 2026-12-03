# B121 자연 문서의 구조 목표로 native AND/OR 조건 학습

2026-10-07 실행 전 계약. 활성 GOAL의 작은 CPU 자연 예측 부품 묶음. B119/B120 모델·원시결과는 변경하지 않는다.

## LM 역할과 질문

LM에서 기대하는 장점은 다음 글자 예측에 도움이 되는 문맥 조건을 native 비트에서 직접 배우고 다른 문서의 출력 장부에도 공유하는 것이다. B119의 저차 XOR 후보는 확인 문서에서 전부 무이득이었고, B120은 알려진 자모 분할이 AND/OR로 표현 가능하지만 자모 한 비트 읽기보다 비쌈을 확인했다. 이번 질문은 더 풍부한 조건을 실제 언어 관측에서 배웠을 때 문서 간 전체 예측 이득이 생기는가다.

BitFlow의 sequential-cover는 이미 AND 마스크를 합성 비트 과제에서 학습했다. B26의 고정 단일 비트조건 트리, B111의 전체 후속 트리와 보조 row bitset, B119의 세 관측 parity 제안과 B120의 공급된 분할 compiler가 가장 가까운 계보다. B121은 BitFlow 방식의 자연 글자 조건 제안 진단이며 새 Boolean 수학·GLIM 최초 발명·조건 성장의 공동우도 최적화라고 부르지 않는다.

## 고정·변경

입력 문서·분할·부모·합법 출력은 B119와 같다. PROP6(0,9,13,24,28,32)10668기호, CONF7(38,49,53,69,80,84,88)10026기호, 합계A13/20694. 동결 후 노출된 B13/24040 개발 기호만 채점하며 독립 최종평가가 아니다. 실제 TRAIN 파일에 A/B가 같이 있으나 조건출생은PROP, 선택은CONF에서만 한다. B13 상태·목표·점수는 동결 전에 생성·선택하지 않는다.

변경은 조건 제안기뿐이다. PROPOSE 부모와 최종 A 부모는 B119/B114 동결본을 재사용해 새 부모fit0. 최근 두 한글의 순서 있는 코드와 비한글 원문 이력을 유지한다. 조건을 쓰는 출력은 branch별 한글 C→V|C→T|CV count+양수 R prior, tau64와 .5 혼합, 비한글/EOS R 유지다. 조건이 없으면 SHARED와 같다. 실제 코드값은 입력주소이고, 출력 count 배열은 통계 장부이며 의미 embedding은 없다. 통합 GLIM 장부 전체가 완성됐다는 주장은 하지 않는다.

모든 표현에서 같은 네 정답 구조 target을 쓴다: 종성 있음, 초성 GLIM 프로그램 길이>=8, 중성 프로그램 길이>=6, 종성 프로그램 길이>=8. 이는 이미 정의된 코드 속성을 엔지니어가 고른 보조 target이며 새 의미 역할 학습이 아니다. 다음 정답 글자는 학습 target에만 쓰고 추론 Read에 넣지 않는다.

## 마스크 성장 학습

PROP 중 과거 두 한글과 현재 한글이 있는 사건만 제안 학습에 쓴다. source는 TRUE/SHUFFLE/JAMO/TOKEN의 기존 두 frame 표현. target별0/1 polarity에서 최대8번 seed 시도·cube당최대4literal. seed는 아직 덮이지 않은 양성 사건을 문서/위치 순으로 정렬해 가운데 것을 고른다. 각 단계는 seed와 같은 값을 갖는 아직 쓰지 않은 source bit를 하나씩 시험한다. 양성지원>=16 중 정밀도 P/(P+N)를 가장 많이 개선하는 bit를 고르고, 정확한 정수 교차곱 비교·동률 낮은 bit 순으로 고정한다. pair lookahead는 없다.

cube 정밀도가 min(.95, 그 polarity의 전역 비율+.10)에 도달하면 멈춘다. 비어있지 않은 마스크·양성지원16·같은 문턱을 충족한 cube만 기록한다. 실패 seed는 제외하고 다음 한정된 시도로 간다. 기록된 cube의 OR prefix를 각각 후보로 보존한다. target4×polarity2×8시도로 최대64후보다. 같은 predicate가 여러 target에서 나와도 하나만 확인한다. 단일 bit 시험 상한은4×2×8×4×116=29696/arm, 다섯arm합148480이며 실제 사용량을 기록한다.

어떤 단일 literal도 정밀도를 엄격하게 개선하지 못하면 그 seed의 성장은 종료한다. pair lookahead가 있던 과거 BitFlow의 XOR 양성을 승계하지 않는다. 폭116 source와 mask는 정확한 Python int를 사용한다. 선택 predicate의 실제 저장 포맷은8byte헤더+clause별128bit mask/value 각16byte이며 uint64 하나로 잘라 넣지 않는다. row bitset은 사건번호를 표현하는 별도 Python int다.

Credit의 성장 목적은 이진 구조 target의 정밀도라는 surrogate다. 전체 문자 공동우도는 이후 다른 문서에서만 후보채택에 사용한다. row subset bitset은 정확 count를 빨리 세는 보조 색인이며 canonical 고유 속도 근거가 아니다. 전역 최적조건이나 모든 XOR 상호작용의 학습을 보장하지 않는다.

## 대조·출력·판정

COVER_TRUE, COVER_LABEL_SHUFFLE(TRUE source, PROP 문서 내 target행을 seed12101로 함께 섞음), COVER_SHUFFLE(글자코드 permutation11901), COVER_JAMO, COVER_TOKEN. 보조 target은 source representation과 상관없이 같고, label shuffle은 조건 제안에만 적용해 target 공동빈도를 보존한다. 실제 출력장부/확인 손실은 섞지 않은 원래 글자다. 표현별 조건 공간·기하·주소 bit폭이 달라 동일 용량의 고유 품질 대조는 아니다.

CONF에서 후보별 PROP count 장부의 전체기호 손실을 SHARED와 비교한다. 양쪽 가지의 PROP/CONF 한글지원 각각>=16, 이득>설명길이+log2(후보수+1),7문서중4문서이득양수인 후보만 채택. 설명길이=3+sum(2+literal수*(ceil(log2(source폭))+1)). 휴리스틱 탐색 벌점이며 통계적 오류확률·실제 byte의 증명은 아니다. score=이득-벌점 최대,동률 predicate tuple순. 조건 확정 뒤 전체A count 재집계·MODEL_FREEZE 저장 뒤 B13 채점한다.

기존 동결 R/FIXED/SUPPORT/SHARED/B119_JAMO 및 새 label-shuffle/source-shuffle/JAMO/TOKEN이 강한 대조다. COVER_TRUE가 전 대조보다 전체BPC>=.002개선, 문서 재표집2000회 seed12102의 최강대조 대비95%구간 하한>0일 때만 LIMITED_DEVELOPMENT_GAIN. 그밖 NO_GAIN_IN_COVER_CONDITION_SCOPE. 새 독립·전체비용·②완료·Transformer 성공으로 승격하지 않는다.

State: 두 한글 native 코드와 원문 부모 이력, 선택된 DNF 및 두 출력 count장부. Write: PROP/전체A의 비음수 빈도. Compose: cube검사를OR, 조건동결 후 문서 count합은 정확 재집계 가능. Read: `(x&mask)==value`의 OR. Credit: 위 surrogate 성장+별도 문서의 전체우도 선택. LegalOutput: 기존 양수 정규화 conditional chain을 상속. 서로 다른 학습조건의 임의 상태합성은 주장하지 않는다.

## 자원·감사·종료

CPU 본30초+감사30초=실패포함자식누적60초,256MiB,산출물64MiB,스레드1. 새자료/GPU/teacher/유료/보호평가/봉인재실행0. main한도 후 자동재시작·seed/지원/깊이 수리 없음. 일반 구현오류는 근거를 보존하고 남은 원래 예산에서만 수정 가능하다. 기존 실패의 cap을 이어 올리는 실행이 아니다.

독립 감사는 learner/core를 import하지 않는다. Unicode 참조에서 실제 문서이력·부모·target속성을 재구성하고 NumPy Boolean 사건 배열로 bitset 성장 trace 전체를 재생한다. Counter로 모든확인/선택/전체A 빈도,전체B 확률,합법dense분포와질량,판정을 검사한다. 동일 입력에서 상충 binarytarget의 무분리와 단일bit 양성 fixture도 확인한다. 사용자에게 단계도와 실패 원인·미확인 범위를 보고한다.

①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL활성. 이 묶음의 완료를 전체 목표 완료로 바꾸지 않는다.
