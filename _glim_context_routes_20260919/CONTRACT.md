# 문맥별 비트 관계 선택의 조합 — 2026-09-19

glim-experiment의 작은 CPU진단. GLIM_DEFAULT_GOAL.md와이전제한유지.
직전64비트쌍 후보는 전문서에서 하나를선택해 기존(10,15)보다개선되지않았다.
이번질문: 문맥종류별로 서로다른후보를선택하는조건부조합은추가효과가있는가?
새로운출력변환/장기기억연산을발명했다고주장하지않는다.

고정: _glim_learned_bit_routes_20260918의64쌍목록/TRUE·SHUFFLE코드/모든후보확률식/
빈도·credit업데이트/문서전선택주기/동률규칙/BASE후보/원문·EOS계약을그대로사용한다.
이전단일전역선택 GLOBAL_TRUE 및 FIXED_TRUE를같은새문서에서다시측정한다.

변경: 기존(older10,newer15)의4분기를문맥조건으로쓴다. TRUE와SHUFFLE은각코드의분기를쓴다.
각조건에서모든64후보의관측전BASE대비추가bits를독립누적한다(조건당64score).
문서시작전각조건의최저score후보를선택(BASE우선동률규칙그대로). 문서내주소선택고정,
문맥h에해당하는조건에서선택된후보를읽는다. 실제y를관측후에만장부/후보score/조건score갱신.
후보별출력장부는공유하므로조건별로별도출력분포를재학습하는16분기모델과는다르다.
한문맥에는하나의후보만읽는결정규칙조합이며확률의임의곱이나독립bit출력을만들지않는다.
조건분할2bit는고정이다. 학습되는것은그조건별로어떤관계를사용할지다.

대조 BASE/FIXED_TRUE/GLOBAL_TRUE/GLOBAL_SHUFFLE/CONTEXT_TRUE/CONTEXT_SHUFFLE/
LOCK_CONTEXT_TRUE(warm직후조건별선택고정,통계·credit는계속학습).
TRUE와SHUFFLE은동일64후보·4조건·256선택score,각후보4분기빈도·credit유지.
GLOBAL와동일후보bank를공유하여조건부선택이추가하는비용을분리한다.
전역대비학습선택파라미터는64→256으로늘며단일fixed대비전체탐색비용도여전히크다.

warm은동일26문서32,355자/32,633사건. 기존warm候補bank의모든통계/credit/전역score가이전과같아야한다.
새TEST는learned_bit_routes의제외목록에그TEST를추가한다.
NIKL_NEWSPAPER_2025_v1.0.zip의동일member/hash,문서내용SHA256 seed context-routes-98601:,
mod5=0/원천순서/0<문서<=8192/최소16384최대24576자. 기존문서·비공백정확문단제외。
MODEL_LOCK후새TEST파싱。prepare는추출용원문을읽음。過去CAL/TEST는중복제외용읽기만。
각정답은사전예측채점후학습하는prequential검사이며동결held-out검사와다름。

주양성기준 CONTEXT_TRUE가 BASE/FIXED_TRUE/GLOBAL_TRUE/CONTEXT_SHUFFLE보다각각>=.01BPC개선。
추가선택갱신효과 CONTEXT_TRUE가LOCK_CONTEXT_TRUE보다>=.005BPC개선,별도판정。
문턱/후보/조건/seed/주기 결과후튜닝없음。작은양성별도보존。
진단범위에서새TEST정답을본조건별최적단일후보oracle을사후계산하여선택/표현한계를분리가능。
oracle은실현성능/채택선택으로쓰지않고해당고정조건·유한후보범위만해석。

준비30초512MiB/실행90초256MiB/독립감사90초256MiB,오류포함child누적240초watchdog。
전체후보확률trace/모든조건별score/문서전선택/최종7예측의독립Counter·Unicode참조식검산。
비용: 후보출력장부/조건점수/문서별선택로그/상태JSON/peak/시간。동예산속도우위주장없음。
SHUFFLE단일seed·다른분기빈도한계유지。GPU/외부모델/봉인재실행없음。
②83%(5/6),③~⑥0%대기。今回단일검사만으로주요채택/전체구조고유성완료처리하지않는다。
