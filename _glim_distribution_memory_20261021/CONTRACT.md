# 분포 기억·비가역 운반 통합 실행 계약

2026-10-21. 분포 기억과 비가역 필드 운반 가설이다. 최종 실행 권한은 사용자 상시 자율 지시이며 개별 승인 요청은 필요 없다. 아래 조건을 최종 레드팀 검토 뒤 CONTRACT.json/LOCK.json으로 봉인한다. 실행 상태는 output/START·PROGRESS·WATCH·AUDIT_WATCH로 판단한다.

## 연구 가설과 대조

과거29route 예측분포의 남은 필드 공동질량을 현재 anchor로 운반하면 현재 BASE와 단순 분포 기억·현재분포만 운반·관측점질량 대체보다 전체 원문을 잘 예측할 수 있는가를 묻는다. 경계 직후만 적용한다. 다른위치로사후확대하지않는다.

seed1103/2801 각각 NATIVE/SHUFFLE/FREE/NO_BIT/CURRENT/IDENTITY/POINT 7개를 학습한다. 14모델과 FROZEN15평가, 두 NATIVE의PACKED/INTEGER4평가를 추가한다. 8meta입력 준비와3codec최종준비1과정을 합쳐42과정이며 별도원문 재생감사를 연결한다.

POINT는 한글을 관측했던 donor만 점질량으로 바꾸고 비한글을 관측했던 donor는 원래 예측분포로 운반한다. 순수 점질량 대조가 아니다. SHUFFLE은 선택기 특징의 필드 패턴 배정만 바꾸며 출력 운반은 같은 합법 필드 연산이다.

NATIVE는 mask별58bitXOR와bias·공통거리, FREE는 동일정보 모든9필드쌍 표, NO_BIT는mask bias·거리다. FREE37002계수, NATIVE474계수라 용량/수치조건이 같다거나 최적화 수렴이 같다고 주장하지 않는다. 두seed는 분할 배치 반복이며 독립코퍼스가 아니다.

## 자료와 동결 배경 재사용

기존216문서의128TRAIN/88개발 평가만 사용한다. 88평가는106147기호의 노출 개발 자료다. 이전 값결속 판에서 완료한 8개96문서 배경 prior를 재사용한다. 이 판의 호출학습/문자열변환을 재실행하는 것이 아니다. 각prior의hash·96/32제외범위를원문과계약으로확인해야한다. 최종은기존JAMO128동결배경이다.

메타입력은 각32개제외문서에서 새 snapshot/memory를 실제로 재생해 만들고, source/mask호출만 전체원문NLL로 학습한다. 현재자료·현재표적을본뒤 donor자격/마스크/경계를고르지않는다. 최종128 배경 통합은 사전 고정한다.

## 학습과 판정

L-BFGS-B32iter·maxfun80·maxls12·maxcor10,ftol1e-10,gtol1e-7,score residual 평균제곱ridge1e-5다. 초기lambda.05·그외0, mixturelogit[-25,log19]다. exactnull은훈련목적에서만선택한다. source/mask 점수는입력쌍F와8mask계수곱을한번계산하며 mask별CSR복제는없다.

주개발관문은각NATIVE가모든등록비NATIVE강대조두seed및FROZEN보다전체BPC.02이상좋고,88문서pairedbootstrap1000·고정seed2026102101의95%하한도양수여야한다. 두NATIVE끼리는서로비교해둘다이기라는불가능한조건을두지않는다. 평균이나좋은seed만선택하지않는다.

강대조별미달은과거기억(CURRENT),운반(IDENTITY),해당점질량대체(POINT),구조선택(FREE/SHUFFLE)의기여미확보로분리한다. FREE등에서방법자체의유용한신호가나와도NATIVE고유신호로옮기지않는다. 개발PASS도미노출확인과재현전획기적결과가아니다.

## 비용·감사·종료

준비 검산도 모두 누적 기록한다. 자연 묶음 신규CPU/경과각3600초·표집합산RSS768MiB·출력1GiB로고정한다. 메타/최종준비와학습·저장/재읽기·예측·감사까지감독한다. 과거배경학습의재사용비용은신규실행과분리하고중복합산하지않는다. 공통snapshot준비를제외한평가추가시간을전체LM시간으로부르지않는다. 이번주관문은품질이며단회codec시간을물리속도승리로세지않는다.

원문재생감사는동결hash/제외문서/전체분모,원래FrozenBelief의전체정답확률,독립원상직접합산의모든최종Q,별도scalarfeature와저장모델의모든최종예측을대조해야한다. 최종평가순서첫24문서의첫적격snapshot각1개를모든11172출력의원래scalar계산과비교한다. 모든최종Q의원상합산은main snapshot kernel의분포를재생해독립직접합산하며,별개kernel로모든시점의전체분포를구한감사는아니다. 배경전체통계를독립재학습하는감사도아니다. audit.py가이범위를구현한다. 메타/최종준비원문p0전수,최종GLIM운반E전수,모든19평가selector전수를대조한다.

오류/상한뒤자동재실행하지않는다. 결과뒤window/경계/mask/width/seed/ridge/상한을수리해잇지않는다. GPU0·외부pretrained/teacher금지다. 루미/레드팀이사후재검토한다. 상시GOALactive·단계②구현2/2·효과0/2,③~⑥대기다.


과정별 경과/CPU 상한은 meta180초·final600초·fit420초·evaluation90초·audit900초이며 누적3600초가 우선한다. 0.1초 CPU/RSS·2초출력 표집이며 OS강제quota가 아니다. 정확성 문턱은 확률차1e-12·문서bits차1e-8이다. 준비 비용은 기존 검산과 봉인 준비 기록을 포함하며 편집/검토 등 미계측 항목을0으로 세지 않는다.

