# B125 관계빈도로 공유 종성 집합을 합치는 학습

2026-10-07 실행 전. 활성 기본 GOAL 유지. 이번 LM 이점 가설은 서로 다른 문자값의 다음 글자 법칙이 비슷하면 학습으로 공유 장부를 합쳐, 희귀 입력의 분산과 중복을 줄이는 것이다. 글림의 종성 부분주소를 관측 기록·공유 집합·조회에 사용하고 C→V|C→T|CV 합법 출력으로 이어간다. 의미 embedding이나 고정 전문가 신뢰 조절을 추가하지 않는다.

## 가까운 과거와 바뀌는 것

B26은 어절 OR 요약의 분기 트리·접두부 후속 장부를 학습했지만 최신 어절 조건만 선택했고 강한 RECENT보다 나빴다. B64는 고정 필드 교체 규칙별 G/H/N 보정의 공유 조건, B65는 최대12개 지원 음절쌍의 모든 두 집합 분할, B66은 같은 계수식의 문서 제외 조건 선택이었다. 단순히 여러 조건을 쓰거나 집합을 학습하는 원리의 첫 발명이 아니다. B109는 공동 후속어절·경계 분기 합성 양성이고 B111은 미지원 공동 출력 질량이 실패 원인이었다. 이번은 어절 OR·단일 규칙 보정·제공 전문가 신뢰가 아니라 **최근 한글 종성값별 완성 글자 count를 합쳐 다수의 출력법칙 집합을 직접 만드는 방식**이다. 여러 집합의 서로 배타적인 조회와 원문 전체 예측을 함께 검사한다. 기존 봉인 노브 수리나 B122 재개가 아니다.

B124의 ㅎ 집합은 사람 지정 조건으로 주입하지 않는다. 개발 문서의 두 이득 사례를 조건 생성·seed·문턱에 쓰지 않는다. 다중 조건 사용이나 집합 학습 자체의 새 발명을 주장하지 않는다.

## 입력·고정 출력

B119 PROP6/10668기호, CONF7/10026기호, A13/20694기호, 이미 노출된 개발 B13/24040기호만 쓴다. 부모는 동결 B119 PROP와 B114 A이며 새 부모 fit0. branch count만 문서 제외하며 R·입력 지원 alphabet은 PROP 전체다. 완전 OOF나 독립 최종 평가 아님. 새 corpus·보호 자료·GPU·teacher·유료0.

활성은 B124와 같이 과거 두 한글이 있고 현재 출력이 한글인 사건이다. source는 최근 한글만 쓴다. TRUE는 native58의 하위23비트 종성 길이+payload를 직접 마스크하고 합법28주소 표로 count 위치를 찾는다. JAMO는 raw Unicode 종성 ordinal을 독립적으로 구한다. SHUFFLE은 기존11901 whole-glyph permutation 후 같은23비트 주소다. 입력 frame의 semantic embedding 없음. 임시 category 번호는 정확한 종성 주소의 위치이며 학습 벡터가 아니다. 전체 native word는 유지한다.

각 source 집합의 완성 한글 count에서 tau64 조건부 chain을 만들고 Q=.5R+.5Hanmass×chain을 쓴다. 비한글·EOS·비활성은 R. 관측되지 않은 PROP source는 명시적인 pooled count로 복귀한다. A 재집계에서도 학습 집합의 범위를 바꾸지 않는다.

## 학습과 선택

PROP에서 관측된 종성값을 각각 하나의 그룹으로 시작한다. 각 그룹은 합법28값 membership mask, 문서별 출력count, 그 문서 count를 제외한 확률 상태를 갖는다. 모든 그룹 쌍의 합치기 후보를 비교한다. 합친 그룹의 document-excluded 로그 확률에서 두 기존 그룹의 같은 사건 로그 확률을 빼면 전체 목적의 정확한 변화량이다. 다른 그룹은 변하지 않는다. 소수7자리 gain>0인 최대 후보를 합친다. 동률은 작은 (leftmask,rightmask). 이득이 없으면 멈춘다. 생성된 새 그룹과 다른 그룹의 후보만 다시 계산하고 영향 없는 쌍의 gain을 재사용한다. 최대28개 시작,27회 merge,729회 pair 평가/source. 탐욕 경로이며 전역 최적 분할 보장 없음.

TRUE/JAMO/SHUFFLE은 같은 절차를 각각 독립 학습한다. TRUE/JAMO가 같은 분할과 품질이면 정상이며 native 고유 품질로 세지 않는다. 자모에 사후 ㅎ 집합을 지정하지 않는다. SHUFFLE과 입력 종성 빈도는 다를 수 있으므로 완벽한 점유빈도 매칭 주장은 하지 않는다.

PROP의 모든 경로 분할과 pooled NONE을 CONF 후보로 둔다. 그룹 수 K의 설명 벌점은 5+ceil(log2 S(28,K)), S는 Stirling number다. 후보 수 탐색 벌점 log2(bank수+1)을 더한다. 이 값은 전체28값 분할의 휴리스틱 회계이며 실제 bytes나 유의성 정리가 아니다. 모든 학습 그룹 PROP·CONF support≥16, CONF SHARED 대비 gain>벌점,7문서 중4문서 양수일 때 채택 가능. 최고 gain−벌점을 소수7자리·partition key로 선택한다. NONE은 SHARED 복귀다. 경로의 같은 분할과 NONE 중복 제거. CONF가 만든 종성 집합 없음.

SEPARATE 대조는28종성별 count와 pooled fallback, MERGE는 배운 집합이다. 모든6모델을 A에서 재집계·직렬화·동결한 뒤 B 상태를 만든다. 강한 고정 R/FIXED/SUPPORT/SHARED/B119_JAMO/B124_GROW_TRUE와 새 SEPARATE3/MERGE3을 비교한다. 주 모델 MERGE_TRUE가 동치 MERGE_JAMO를 제외한 모든 대조보다 .002BPC 이상 좋고, 문서bootstrap2000회 seed12501의 최강 이득95%하한>0이면 LIMITED_DEVELOPMENT_GROUP_GAIN. 아니면 NO_GAIN_IN_GROUP_MERGE_SCOPE. 동치 자모의 같은 결과는 고유성 실패를 감추는 것이 아니라 비전용 관계 학습 범위를 명시하는 것이다. native 전용품질·전체비용 우위·TF승리는 별도 미확인이다.

## State·Write·Compose·Read·Credit·LegalOutput

State는 실제 canonical 종성 주소와 출력count를 공유하는 학습 집합이다. Write는 source 부분주소·출력glyph에 정수count를 더한다. Compose는 같은 집합의 count를 더하고 배타적 두 집합을 합친다. 다른 모델의 학습된 집합 합성은 보장하지 않는다. Read는 native field mask→28주소 표→학습 집합→조건부 count다. JAMO는 ordinal→동일 역할 표다. Credit은 문서 제외 합치기 gain과 별도 CONF 경로 선택. LegalOutput은 위 양수 정규화 chain. 주소표가 존재한다는 사실을 의미 vector화라고 하지 않고, lookup 비용이 사라졌다고도 하지 않는다.

## 자원·감사·순차 위치

CPU thread1 main30초+audit30초, 실패 포함 자식누적60초,256MiB,64MiB. 시작 전 계약·코드·입력 잠금. 중단 뒤 재개·상한·벌점·seed 수리 없음. append WATCH와 단계별 중간 기록을 보존한다. 전체 fit/prepare/저장/reload/개발 예측은 main WATCH에 포함한다. 전력·TF 비교·같은 품질 전용 하드웨어 비용은 미측정이다.

독립 감사는 새 core를 import하지 않는다. raw Unicode 원문 상태와 기존 Unicode R 참조, np.unique count, 독립 합치기 재생으로 모든 pair gain·경로·CONF 선택을 검산한다. Counter로 최종 A 장부와 B 확률·합법dense질량을 확인한다. 옛 기준선은 B124의 동결 예측과 독립 감사 hash를 재사용한다고 명시한다. 같은 합법 source를 읽는 TRUE/JAMO 동치, target-blind source, 합성 안정2집합/무관계pooled, 동결 장부 shard합도 검사한다.

①100%(4/4),②83%(5/6),③~⑥0%대기,최종0% GOAL활성. 이번의 그룹 생성·검산·조건부 양성을 남은 독립 일반 관계 관문으로 대체하지 않는다.
