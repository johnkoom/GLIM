# B74 후보: 지원량 수송 위에서 source 관계의 추가 Credit

2026-10-03. B73 부품은 구현/실행/독립검산 PASS, B74는 **미구현·미실행 자연 CPU 후보**다. 목적은 generic support 보정의 양성을 재포장하는 것이 아니라 source 비트 조건이 더하는 예측 증거를 같은 지원량의 ROOT 위에서 평가하는 것이다. LM 장점 경로는 `합법 후보 지원량→잘 배운 출력의 훼손 감소→문맥 source에 남는 오차의 Credit→작은 장부의 재사용 관계`다. ultimate goal 유지.

## 고정할 기본 범위

새 corpus/보호 평가/GPU/봉인 해제 없이 B71의 기존51 exposed innerFIT 문서,26TRAIN/25EVAL 및 두13 TRAIN 부모를 유지한다. TRAIN은 반대13 OOF, EVAL은 각 부모의 변환Q를 평균한다. B72를 보고 세운 개발 가설이므로 동일 EVAL은 새 독립 최종 검증이 아니다. 기존 source B.LAST/q>=0, TRUE/SHUFFLE/JAMO_BIN/TOKEN_EQUAL과 적격 지원·top3 role registry를 유지한다. 실제 input/자원 계약은 구현 전 별도 동결한다.

## 달라지는 연산

각 parent의 고정 c2 count에서 **가능한 recipient mate** b(f),c(f)의 지원량을 읽어 B73 edge gate를 만든다. actual y의 unseen을 보고 Q(y)에 사후 gate를 씌우지 않는다. 같은 frame의 모든 mate는 동일 prior 지원량과 두 강도를 공유한다. 서로 다른 parent count에는 서로 다른 gate를 적용한다. 평균P나 합친count에 하나의 변환을 적용하지 않는다.

source 없는 adaptive ROOT도 모든 동일 graph/강도 후보를 독립 선택한다. SOURCE는 같은 graph에 두 leaf의 강도를 학습하며 동일 graph에서의 matched ROOT도 남긴다. ROOT가 선택하지 않은 graph를 shortlist에서 지우지 않는다. source 조건부로만 유용한 관계가 ROOT filtering 때문에 사라지면 연구 질문을 바꿔버리는 것이다.

## 실제 채택과 대조

identity/ROOT/source를 **같은 TRAIN 순이득 경쟁**에 둔다. SOURCE가 비용 포함 TRAIN 순이득에서 전체 adaptive ROOT를 못 넘으면 source를 채택하지 않는다. family별로 강제로 source packet을 고른 뒤 EVAL의 작은 양성만 성공이라고 부르지 않는다. HEADER·방향·순서·gate language·source 주소·모든 강도의 실제 compiled packet을 동결하고 부모/조회/임시공간과 분리 회계한다.

EVAL 추가 이득은 source선택 packet vs①global adaptive ROOT,②같은 output graph의 matched adaptive ROOT를 함께 검사한다. TRUE/SHUFFLE/JAMO/TOKEN의 후보수·leaf support 차이와 총조회 비용을 보존한다. 이 비교만으로 canonical 소유권/전체 LM/Transformer 승리를 선언하지 않는다.

메커니즘 대조는 adaptive DIRECTED vs unconditional DIRECTED, samegate SWAP, SINGLE, identity다. SWAP의 하나의 a/b 교환에 양 방향이 같은 eta/gate를 공유해야 한다. 각 방향 recipient support를 따로 적용하는 asymmetrical 연산을 SWAP이라고 부르지 않는다. 필요한 합법성 검사는 실제 코드 경로에 맞춰 선행한다.

## 검증과 실패 구분

TRAIN prior에는 현재 문서·target의 관측을 넣지 않는다. parser 주소는 정답 이전 상태다. EVAL labels/count를 Write하지 않고 descriptor·rates·packets를 먼저 저장한다. 전체 원문 문자·비한글·EOS 분모, q0/내부·global support·실제 affected 지원량, 개별부모/혼합 차이를 분리한다.

native packed mate와 Unicode 참조, parent count의 독립 Counter, fixedpoint/dense 합법성, 실제 TRAIN 선별·가장 좋은 SOURCE와 ROOT 비교, EVAL 전체 점수·packet·freeze를 검산한다. 시간/메모리/모든 실패를 누적한다. full89,392B snapshot을 각 문맥·후보별로 복제하는 구현을 두 강도16B만으로 작다고 보고하지 않는다. 자연 batch/sparse Read에서 sideinfo 조회·전처리·캐시의 전체 비용을 측정한다.

ROOT만 양성: useful calibration signal, source 관계 미달. SOURCE TRAIN 비용미달: 현재 조건의 추가 Credit 부족. TRAIN 통과/EVAL 미달: 노출 개발 문서 전이 실패. TRUE가 구조 대조를 못 넘음: canonical source 기여 미확인. prior에 현재target 포함/mate별 gate 불일치: 구현 불일치, 품질 판정 불가. source 양성도 최종 독립 자료·일반 예측·통합 비용 검증 전에는 제한적 진전이다.

①100%,②83%체크리스트·현재,③~⑥0대기,목표0%,goal활성. CPU/입력/종료 한도는 실제 실행 계약을 작성하기 전 임의로 늘리지 않는다.
