# 다음 자연 driver 준비 범위

상태: PREPARATION_ONLY_NOT_EXECUTION_READY. math core 수정은 통과했지만 자연 승인이나 driver 완료가 아니다. 기존 자연 one-shot을 재사용하지 않는다.

다음 구현은 기존 노출 FIT_A13/20694기호와 개발 B13/24040기호를 대상으로 하는 driver다. 새로운 보호/미노출 자료는 포함하지 않는다. 현재 학습한 math theta를 자연 모델 초기값으로 가져오지 않고 zero에서 시작한다. 같은12관계·전체 원문 Credit를 실제 stream에 연결해야 한다.

부모는 각 FIT문서를 제외한R를 사용한다. 원래R층/state/key/count를 독립 raw replay로 확인하고, 해당 문서의 count를 제거한 부모를 query한다. 관계모델의학습행에현재문서의정답count를먼저넣지않는다. OOF행으로관계계수를학습했으므로그행점수는관계모델의독립성능이아니다. FIT완료뒤fullA부모와계수/코덱/구조를동결한후B를채점한다.

현재prefix가pure-Han일때관측된끝4glyph만source로사용한다. 비활성prefix에서는phi0으로R에복귀한다. activeprefix의다음비한글/경계/EOS도전체Z와loss에포함한다. 거리/field값/미래완성word신규성을정답으로선택하지않는다.

대조는R,기존강한FIXED 구조공유,직전위치만,global HAN질량만,native12관계,입력구조순열12관계,독립JAMO12관계다. candidate는R위의새관계residual이고FIXED는별도최강대조다. fixed 출력까지이미현재parent에연결했다고하지않는다. 모든관계학습모형은동일문서제외R/regularization/whole raw Credit로학습하고계수·iteration·certificate를관문이전에저장한다.

driver는조건부분포의packed joint mask/mass와관측phi를만들고certified solver에전달한다. sparse parent준비/partition/cell코덱·캐시·임시공간을비용에포함한다. coefficient학습이끝나면읽기모델/부모hash를동결한다. 강한FIXED의새구현은저장된기존R/TRUE통계와확률/원문정렬이맞는지확인해야한다.

이전자연초안의개발문턱(모든강한대조보다0.002BPC개선및문서최강대조이득하한>0)을유지하는방향이다. 실제입력hash/seed/총CPU·메모리·fit수·상한/감사/종료행동은driver준비후실행전계약에서고정한다. 노출B는개발품질이며통과해도LIMITED_SIGNAL이다. 미노출단어군/문서재현과총비용은별도다.

이번에완료한것은수학학습core의검증이다. raw replay/문서별parent분리/FIXED재구성/원문score/audit/watch자원범위는아직구현·검증해야한다. 승인질문은실제driver와review가능한실행계약이준비된뒤에만한다. 같은math source/72관측의추가최적화수리를새연구로이어가지않는다.
