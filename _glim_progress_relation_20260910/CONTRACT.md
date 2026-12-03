# 진행 상태별 후속 관계 학습 — CPU 진단

2026-09-10. 사용자 ㄱㄱ에 따라 사용량 조절에서 상태별 관계 학습으로 넘어가는 최소 대조.
새 split salt progress-relation-97501. 기존 selector, soft-rules, natural-pair,
residual-condition, progress-gate 입력의 문서ID/정확 비공백 문단 제외.
같은 뉴스 member, TRAIN>=65536/CAL>=16384/TEST>=16384자, 문서당<=8192자.
전체 원문과 EOS, 비한글, 태그 보존. 입력 준비512MiB/60초, 실행192MiB/120초,
감사192MiB/180초, 누적 child360초, 출력32MiB. GPU/외부모델/봉인재실행 없음.

고정: canonical58 bit10/bit15의4분기와 STRONG 기준선. 이전 비트 선택은 그대로
사용하며 새 구조 탐색은 하지 않는다. parent R=(해당4분기 완성문자카운트+32P0)/(분기총량+32).
P0/STRONG의 전체Unicode+EOS 및33설정은 직전 progress-gate 계약과 같다.

모델5개:
- STRONG: 보조 관계 없음.
- PARENT: 기존4분기 관계, RUN(과거 연속한글2/3/4+)별eta3개.
- CHILD_RUN: RUN3개×비트4분기=12개 후속 카운트. 각 child는32개 의사관측의
  parent R로 smoothing: Rchild=(child문자카운트+32Rparent)/(child총량+32).
- CHILD_HASH: 과거누적hash3개×비트4분기=12개. 같은 parent와 smoothing.
- CHILD_FREQ: fit문서의실제2글자문맥빈도0/1~3/4+×비트4분기=12개. 같은 parent와 smoothing.

모든 보조 모델의 사용량 선택은 동일 RUN 세 범주다. 따라서 HASH/FREQ 비교는
사용량 조건을 바꾸지 않고 하위 관계를 나누는 조건만 바꾼다. 추가12카운트분기,
eta3개,alpha1개로 capacity를 맞춘다. 실제 저장된 셀수와 byte는 다를 수 있어 별도 측정한다.
CHILD는 parent4분기도 보존하므로 총분포노드16개;12개만 저장한다고 계산하지 않는다.
parent의공유기능이유익한지/평활32의최적성/58비트소유권을독립검사하는실험은아니다.

RUN은 문단마다0, 한글이면증가/4에서포화, 비한글이면0. HASH seed97502,
이전까지읽은각글자c에대해(h xor(c+1))*1099511628211 mod2^64.
TRAIN전체HH의RUN범주비율을hash구간threshold로사용(OOF는입력분포만공유).
기대비율대조이며실제빈도동일shuffle/정보완전제거라고주장하지않는다.
FREQ child의학습/질의범주는해당fit집합으로동결된문맥총량으로계산한다.
fit에서0빈도child가비어있는것은명세대로이며parent로되돌아간다.

네 whole-document TRAIN prefix8192/16384/32768/65536 각각:
TRAIN문서짝/홀2fold,다른fold카운트로OOF STRONG33설정선택.
각모델별OOF 실제최종손실로 RUN범주별eta ∈0,1/16,1/8,1/4,1/2,1선택.
fullTRAINrefit후 CAL에서공통STRONG33설정및모델별alpha ∈0,1/4,1/2,1선택.
alpha는eta에곱한다.동점1e-9bits이면작은값우선.모든모델잠금후TEST개방.
위치별on/off나새TEST의정답으로선택하지않는다.

주판정:최대 CHILD_RUN이PARENT보다>=0.01원문BPC개선+95%문서bootstrap하한>0.
STRONG/CHILD_HASH/CHILD_FREQ대비도동일문턱별도보고.
bootstrap2000회seed97503,다중비교보정없음.네규모동일TEST,독립재현으로부르지않음.
사전원인분해:CHILD_RUN vsPARENT의 RUN2/3/4+별bits,새문맥/관측문맥별bits.
각규모의학습OOF eta와CALalpha를함께기록.주문턱실패로다른양성삭제하지않음.

State:공통문자장부,parent4,각child12카운트,gate,최근2글자/RUN/hash.
Write:관측한입력상태와비트분기에완성후속카운트를누적.
Compose:분기정의와fit빈도등의메타데이터가같으면shard카운트정확합산가능.
서로다르게fit된FREQ범주/선택완료모델이항상합성가능하다고하지않음.
Read:과거상태로child조회,parent를공유하고RUN gate로사용.
Credit:카운트갱신+문서OOF손실로eta+CAL손실로alpha.
LegalOutput:완성Unicode문자/EOS의양수정규화분포를혼합,독립출력비트곱없음.

독립감사:분할/fold중복,고정bit분기,child/parent카운트,메타데이터고정shard합,
모든설정/eta/alpha선택,TEST확률/문서점수/bootstrap/정규화/원인분해/보호해시.
원본코드/결과를보존하며이진단을새장문언어모델완성이나세계최초연산으로표시하지않는다.
