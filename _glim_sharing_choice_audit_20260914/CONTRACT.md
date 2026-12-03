# 고정 공유 후보의 선택 가능성과 문서 간 일관성

2026-09-14. 사용자 '성공 해보자 ㄱ ㄱ'에 따라 직전 실패의 원인 분리 CPU 진단.
모델/분포 재학습·새 코퍼스·GPU·봉인 후보 재실행 없음. glim-experiment의 작은 진단 범위.
기존 sharing_exception의 STATE_FULL/beta64/6필드 donor/BASE 확률을 그대로 사용.
이미 열람한 DEVTEST13문서20,735자의 사후 분석이다. 새 최종시험/모델채택으로 사용하지 않음.

고정 후보: BASE와 SHARE_d 6개. 비HH는 모두 BASE. 기존 결과의 EOS 별도 계약 유지.
원문글자와 EOS 확률 성분 전부 저장, 원문BPC 및 EOS 손실 별도.

질문1: 현재공유장부에 이용가능한 이득이 전혀없는가, 선택에따라 달라지는가?
- GLOBAL_ORACLE: DEVTEST 원문 정답으로 전역7후보 중최선. 배포성능으로세지않음.
- FIXED_CONTEXT_ORACLE: 기존 선택필드1과BASE 중 문맥h별최선.
- SIX_CONTEXT_ORACLE: 각두글자h에 대해 원문loss합최소인7후보를선택.
  이것은 문맥당고정된이산선택7개 범위의 최대개선일뿐, 모든연속혼합/추가문맥의상한은아님.
- EVENT_ORACLE: 사건별최선. 정답을보기때문에실행불가. 앞의문맥별선택과차이는
  같은h 안의선택변동을뜻할수있으나 추가문맥학습가능성의증명은아님.
- 원래FIT에 있었던h/없던h, 문서1개에서만나온h/2개이상h별이득을분리.

질문2: 그이득을 정답이없는문서로 옮길 기초적일관성이있는가?
- LODO_DIAGNOSTIC: DEVTEST의한문서를빼고 나머지12문서의원문손실로 h별후보를고른다.
- h가 서로다른다른문서2개이상에있고, 선택후보가BASE보다총2bits넘게유리할때만사용.
  그외BASE. 현재문서정답은 해당문서의규칙선택에쓰지않는다. 파라미터/seed변경없음.
- FIT분포는고정. DEVTEST를선택자료로재사용한사후문서교차진단이며, 원래모델의동결성능/
  최초독립재현으로보고하지않는다. 문서별지식이서로다른13개진단선택기를전체로합산한다.
- LODO와oracle의격차는빈도부족/선택불안정/문서차이등을포함한다. 한원인으로확정하지않음.
- 작은구성진단문턱: LODO가 BASE보다원문0.01BPC이상좋으면 CROSS_DOCUMENT_DIAGNOSTIC_SIGNAL.
  미달이고 SIX_CONTEXT_ORACLE만0.01이상이면 ORACLE_ONLY_HEADROOM. 그외 LIMITED_CANDIDATE_HEADROOM.
  어떤판정도②진척/모델채택/GLIM고유효과로세지않음.

진단tie는1e-9bits 이내 작은후보번호, BASE번호0. 출력확률은항상기존후보중하나.
대상h의 EOS에대해서는원문으로고른같은규칙사용, EOS원문이득으로합산금지.
자료가없는조건에서손실분모0이면미측정으로표시.

원본 STATE/FIT/DEVTEST/RESULT/MODEL_LOCK/TEST_PROBABILITIES/코드run.py,audit.py,
encoder/goal hash를시작/종료에확인. 기존파일변경없음.
주실행은 STATE_FULL에서확률복원. 독립감사는원래Unicode역할 참조기로FIT카운트를재집계해
확률7개전체와oracle/LODO결정을별도계산. 기존모델성능도backmatch.
CPU진단/감사/오류수정총120초,각256MiB. 기본30/60초,나머지30초오류수정한도.
외부watchdog. ①100%,②83%,③~⑥0%유지.
