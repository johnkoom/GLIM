# 지속 관계 상태와 cross-local 반응: 고정 합성 학습

기준은 닫힌 `_glim_register_support_certificate_repair_20261011/NEXT_CONTRACT.md`다. 그 계약·이전 지원 증명·기존 GOAL·과거 source/LOCK은 수정하지 않는다. 이번은 활성 GOAL이 허용하는 작은 CPU 합성 진단이며 자연어·GPU·새 자료·유료·봉인 해제는0이다.

이전 goal turn은 지원 증명의 실제 검산과 불가능한 계약 종료를 수행했으므로 PROGRESS다. 이번은 준비만 반복하지 않고 구현·학습·동결 채점으로 다음 판단을 얻는다.

LM 이점/비트 역할/계보/State-Write-Compose-Read-Credit-LegalOutput/후속 행동은 NEXT_CONTRACT 그대로다. 최대220fit, 기존 TRAIN4문서1796기호, 첫 local bit1/table3와 부모 count, fixture bit1, ridge2, 초기0,80iteration/20line-search,gradient infinity1e-5를 고정한다. theta gauge는 각19초성벡터 평균0이다. global/model/table tie1e-9를 고정한다.

## 실행 전 해소하는 구현 선택

실제 Credit 단위는 bit이며 원문 -log2(Q)+2sum(theta^2)다. L-BFGS-B는 bound 없이 사용한다. ftol1e-14, gtol1e-7로 고정하며 직접 gradient 재계산1e-5 관문을 적용한다. observed lexical mixture는 비볼록일 수 있으므로 국소 stationarity만 주장한다.

whole raw 부모 손실 상수를 빼는 sum[-log2(Q/Q0)]+ridge를 수치적으로 적합한다. 상수 소거가 같은 가족의 선택 순위를 바꾸지 않음을 부품 검사한다. full raw loss는 부모 상수를 더해 기록한다. 종료 수치경로까지 원래 표현과 같다고 주장하지 않는다.

GLOBAL의beta는0, REC/ONE/TWO/BLIND는alpha+(2m-1)beta다. STATIC SOURCE/CONTEXT/PAIR는각2/2/4개의19초성 반응을 current local부모위에서 공유한다. ABSOLUTE_MEMORY는2개의19초성softmax에서local부모를버리되, eligibility 밖은기존fixed출력이다. 모든 팔에 숫자ridge2를쓰지만 좌표와 출력 자유도가다르므로 동일예측규제가아니다. BLIND16은동일REC16적합을재사용하고그하위후보중독립최선을고른다. 전체적합최대220, 중복없으면실제204다. CONST는BLIND/REC속에있어보정차원혼동을견제한다.

생산 grouping은core.WordClock의정답전state/event로만계산한다. independent Unicode parser로모든후보group을대조한다. 학습에서는현재output class만label로쓰며target_offsets/정답parity/memoryteacher는주입하지않는다. target 위치는모델동결뒤보고와등록gate에만쓴다.

합성의lexical/Han/prior/tail이일정한것을전부assert한후문서·local·memory별19출력count로rawNLL을집계한다. 이는이입력의loss를정확히압축한것이며일반자연어학습기의완성은아니다. 부모도각문서의관측전체를제외해만들고원래full부모는동결채점에쓴다. 반응선택은전체TRAIN을보므로독립OOF가아니다.

## 검산·실패 기준

부품: native관측과독립Unicodegroup동치, 실제rawgradient 수치미분오차<=1e-5, 정규화오차<=1e-12, theta0복귀확률<=1e-12, full-minus-centered손실상수일치오차<=1e-9bits를요구한다. 최소2개비영thetafixture와REL/ABS/STATIC식을검사한다. fit결과는직접gradient검사하고미완료후보를버리고다른후보를채택하지않는다.

모델동결뒤n4/5/6/7 각각에서주REC가모든대조중최선보다wholeBPC0.002와target0.1bit이상좋아야한다. 입력값무시표는관계입력PASS가아니다. reversed target은진단만이다. 별도scalar softmax/raw parser로전체prob/NLL을검산한다. JAMO동일predicate clone은가능한경우추가동치검사하며독립JAMO학습이나구조고유효과로세지않는다.

최적화미완료는INCONCLUSIVE_UNCERTIFIED_OPTIMIZATION,상한은INCONCLUSIVE_EXECUTION_BUDGET,검산불일치는IMPLEMENTATION_MISMATCH다. 품질관문실패는NO_GAIN_IN_REGISTERED_CROSS_LOCAL_SYNTHETIC_SCOPE로현재fixed-parent결합을종료한다. seed/ridge/bit/상태 수리나target위치주입으로같은실험을재개하지않는다. 합성PASS도자연어READY나단계②완료가아니다.

## 비용

thread1,실행준비+부품+fit+동결채점+감사합60초,child55초,WATCH포함60초,combinedsampledworking-set256MiB,log2MiB,artifact32MiB,각1회다. 준비스크립트시간을WATCH시간에합산한다. source작성·레드팀·보고는미측정으로구분하며0이라고쓰지않는다. 매fit상태는TRACE.jsonl에남긴다. 예외·cap·출력변경이면종료하고자동재실행하지않는다. 원래준비계약과새실행선택을START에hash로묶는다.
