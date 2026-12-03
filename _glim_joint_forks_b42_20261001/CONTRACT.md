# B42 후보: 자연 원문의 공동 Fork 관계 규칙

2026-10-01. 설계만 작성, 미실행. B41은 제공된 source의 분산된 약한 관계 증거를 정당한 공유 비용으로 선택하는 필요조건을 통과했다. 자연 실패 원인을 확정하거나 일반 성능을 입증한 것은 아니다.

LM 이점 경로: `ordered canonical source bits → 같은 부분조건이 여러 합법 출력 Fork를 설명 → source 조건을 한번 읽고 출력 경로의 보정을 함께 실행 → 독립 문서 원문 예측 증거로 선택`. 현재 단계②의 Credit/Read 연결을 검사한다. 실제 조회 비용 이점은 별도 계측이며 조건 공유 자체를 속도 우위로 세지 않는다.

## 고정과 변경

부모·분할·입력 위치·source 후보·지원량·BPC/문서/미노출 어절 gate는 B38 그대로다. B40 OUT Credit을 함께 적용하지 않아 두 변경을 섞지 않는다. innerFIT/GROW의 원래 full RECENT 부모에서 N/G/H를 계산하고 단일곱률 보정theta=clip(G/(H+1),±1)을 유지한다. output pool도 B38의16Fork를 고정한다.

8모델 CURRENT_SINGLE/CURRENT_JOINT/TRUE_SINGLE/TRUE_JOINT/SHUFFLE/TOKEN/JAMO/UNDIR의 기존 source registry를 보존한다. 여기서 SINGLE/JOINT는 source 조건 차수이며 두 output Fork를 쓰는 것은 모든 입력 대조에서 동일하게 허용한다. 새 bit 위치·조건 차수·부모 범위는 추가하지 않는다.

변경은 같은 source condition에서 최대2Fork를 함께 채택하는 것이다. 하나의 output 경로의 logratio는 그 경로에 속한 선택 Fork들의 원래 조건부 b에 대한 logratio 합이다. 조상/자식 또는 서로 다른 branch 모두 허용한다. source bit 두개까지/조건group네개까지이므로 joint 보정계수 최대8개다. 기존 max4에서 늘어난 파라미터를 비용에 전부 반영한다.

각 source 후보는1Fork16개+2Fork120개를 검사한다. 기존대로 각 Fork의 존재하는 source group이>=2개이고 최소512관측이어야 한다. pair는 양Fork가 각각 지원 gate를 통과해야 한다. 합쳐진 source group label의 union을 C로 놓고 D=C×k개 계수를 보수적으로 과금한다. 없는 group coefficient는0이며 그것을 이유로 비용을 임의로 줄이지 않는다.

## 공유 규칙 비용과 선택

source 주소 비용은 `(C-1)log2M`을 한 번 내고, output subset 비용은single/multi flag1bit와 single일 때`(C-1)log2Q`, pair일 때`log2(Q-1)+(C-1)log2choose(Q,2)`를 낸다. parameter 비용은`max(Dlog2(3)+log2N,D*0.5log2N)`이며 원래 종료1bit도 유지한다. Q는원래min6이상,여기서는16이다. single은 B36/B38 원래cost+1bit, pair는합친support group과모든계수를 과금한다. 기존 source2bit family의 주소 비용을 더 작게 바꾸지 않는다.

FIT의 가지별 근사 이득을 합해 전체 규칙의 rank를 계산한다. source 후보별 single/pair 모두를 등록된 순서로 검사하고 전체 모델당 shortlist24개만 별도 innerSELECT에서 정확한 **joint 전체분포**의 예측 이득으로 평가한다. 이것은 모든 pair의 SELECT 전수 검사가 아니다. exact gain은 같은 target에서 합성한 logratio로 계산하며 branch별 횟수를 전체 사건 수로 잘못 나누거나 중복 BPC로 합치지 않는다.

source 없는 ROOT도 같은 최대2Fork/계수2개의 joint 선택을 허용한다. ROOT subset 비용과 모든계수를 과금하고, condition 선택은 원래처럼 ROOT의 채택 SELECT gain 대비추가 cost를 넘겨야 한다. ROOT가 단일로 제한된 약한 대조를 만들지 않는다.

SOURCE+OUTPUT 주소의 ideal penalty와 실제 파일/배열/캐시/codec 비용을 구분한다. pair등록·rank행은숫자 archive로 보존하여 Python JSON float객체/메모리를 불필요하게 늘리지 않는다. min512/선택비용/원래 quality gate를 결과 뒤에 완화하지 않는다.

## 사전 검사·자연 판정·예산

B41의 distributed weak law·singlecost복원(+flag1bit)·NULL·부모중복·nested path sum과 일반 C2/3/4의 absent-group union/D 과금·ROOT·source swap·전체 공동분포를 자연 실행 전에 독립 검산한다. fixed-parent N/G/H 합성 범위도 유지한다.

INNER_SELECTION을CAL/DEV채점 전에 기록하고GROWrefit·원래CAL q10bitEvidence·DEV전체 원문·문서CI·새 어절층을 검산한다. BASE/RECENT/PAIR 및B38 oneFork 원문값도 대조한다. TRUE의관계양성은CURRENT/ROOT/TRUE_SINGLE/SHUFFLE/TOKEN/SWAP의 원래 문턱을 그대로 통과해야 하며,JAMO의동정보 결과도보고한다. 출력codec은공통이므로입력의GLIM기여와출력공동학습의일반효과를구분한다.

CPU main60초+독립audit60초,실패포함합계120초,512MiB,thread1. 출력subset≤2·source기존8모델·shortlist각24를사전고정한다. 모든등록subset/지원/곱률계수/가산rank/공동확률/기존비교/선택/metrics/CI/gates/비용을독립Counter와문자열source에서검산한다. 구현·입력·계약·기존결과hash잠금 후 실행하고,한도에 닿으면 종료·보존한다. 후속 검산이 필요해도 원래 비용을 지우거나 최초120초 내 완료로 바꾸지 않는다.

노출DEV의양성은탐색증거이며②완료에는별도미노출문서·단어군검증이필요하다. 기존B25CAL/TESTform·B10HOLDOUT·봉인Writer·외부pretrained·GPU는미사용한다. ①100%,②83%,③~⑥0%·대기,목표0%유지.
