# B80: 고정 부분필드/결속 언어의 TRAIN 최적화 인증

LM 인과 경로는B79와같다: canonical packed58완료word→context/source완전field비교→programme/source결속→wholeword posteriorCredit→고정COPY질량의선택. B79 EM40에는TRAIN feasible개선방향이남았다. 이번질문은같은언어를충분히적합한뒤새word값/문서선택이강한기준보다좋은가다. 새word표/의미query/연산발명으로주장하지않는다.

TRAIN26/EVAL25·COUNT_ROUTE·source8·모든189프로그램/81SINGLE·seed7901·prior총1(.5ROOT/.5programme균등)·copy-positive log목적·고정BASE/COPY질량·전체어절/경계·대조/문턱은B79그대로다. 변경은EM40 대신TRAIN objective accuracy로종료하는convexmixture solver다. 같은노출개발EVAL이므로독립재현아님. 평가로solver/정확도/회차를고르지않는다. 원본B79불변. GPU/새corpus/외부teacher/보호자료/봉인재실행없음.

CPU child누적120초/512MiB/thread1: smoke5/main55/audit50/오류잔여10. 시간총한도가회차보다우선. 모델당최대100 Newton update,모든모델/오류시도누적500update. 모든gradient조회/update를append-onlyTRACE로기록한다. 실패시원본code/LOCK/log보존. 정확도실패는INCONCLUSIVE_OPTIMIZATION으로종료하며EVAL의미내용을읽지않는다.

## 변경된 Credit 최적화

각expert의TRAIN copy-positive likelihood행렬F는B79고정. 목적f(π)=sum log(Fπ)+sum a logπ,π>0,sumπ=1,a는고정prior다. 비복사full목적은상수차다. B79π로warmstart한다. 정확히동일한TRAIN likelihood column은그룹으로모아α를합하고,그룹질량은원래α비율로분배한다. logprior최대화의정확한split이며TRAIN목적을바꾸지않는다. EVAL에서동일column이라는가정은하지않고원래expertπ를복원한다. 일반적인최적화중복제거이며GLIM구조공유성과가아니다.

g=F.T/(Fπ)+a/π, H=F.T diag((Fπ)^−2)F+diag(a/π²). Hπ=g이므로v=H^-1 1,d=π−v/(1.Tv). Woodbury로260row 저랭크 system만풀고dense1513H는만들지않는다. residual≤1e-7·sumd≤1e-10·상승방향확인. 양수보존.99boundary step,Armijo1e-4·최대40 backtracking1/2. 실제비용이저렴하다는주장은측정전미확인.

최종원래π의직접gradient로gap=max(g)−π.dot(g)≤**0.01nat**를TRUE/TIME_ONLY/GLYPH/SINGLE_FIELD/SHUFFLE/JAMO 전부확인해야한다. concave목적의전역최적점까지정규화TRAIN목적오차상계이며,EVAL이득/최대예측한계의인증은아니다. 독립auditor가원래expert행렬과π로gap/objective를재계산한다. solver경로500회를별도로반복하지않는다.

## Freeze / 평가 / 판정

전모델TRAIN인증성공시모델/그룹/prior/TRACE/인증을TRAIN_FREEZE에잠근뒤B79 EVAL matching/원문성분을의미내용으로읽어단회평가한다. 기존B79matching/codec/rawaudit는hash재사용하며변경된solver/복원π/gap/전체점수/CI를검산한다. 모델/stop후수정없음.

B79사전LIMITED_JOINT_BINDING_GAIN 조건유지: TRUE전체와관측전unseen-pool층이COUNT/TIME_ONLY/GLYPH/SINGLE_FIELD/SHUFFLE/TRUE_SWAP보다낮은손실;문서bootstrap2000 seed7901로TRUE−COUNT및각재표집최강비TRUE대조95%하한>0;실제TRAIN밖copiedtarget>=20types/8docs. JAMO는동일matching/fit/prediction이어야하며품질승리대상이아님. 음성차이=0·BASE/COPYmass보존·eligible내SWAP검산. 표본미달INCONCLUSIVE_SAMPLE,인증통과후품질미달NO_GAIN_IN_CERTIFIED_BINDING_SCOPE. 작은개발양성도②완료/GLIM소유권/총비용/Transformer승리가아님.

①100%,②83%(5/6)기존체크리스트현재,③~⑥0대기,목표0%·goal활성. 정확도미달시EVAL을열지않고증거부족으로보고한다.
