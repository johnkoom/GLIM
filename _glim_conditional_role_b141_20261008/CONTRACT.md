# B141 부모값 없는 공유 반응 학습

②의 남은 관문은 자연 관계 발견과 새 단어군·문서 예측 이득 재현이다. 이번은 제공된 부모값과 동결 반응library의 결손을 바꾸는 작은 개발 부품 검사다. B139 합성 FIT/HIDDEN은 이미 노출됐으므로 독립 평가나 새로운 검증자료로 부르지 않는다. B140의 library/seed/prior/grid/η 품질 경로는 닫힌 채 유지한다.

## LM 역할·변경

source별 기본 성향을 조건부 학습에서 소거하고, context 반응과 source/context 집단을 실제 우도로 선택한다. 기본 성향 없이 예측한다는 뜻은 아니다. 선택 뒤 FIT만으로 source절편α를 추정해 일반 원문 확률로 복원한다. 제공 부모0,역할truth0,θ상속0이다. canonical GLIM의 가역 주소는 단어·문맥·출력·문자부모를 연결한다. 내부glyph 구조로 품질을 개선했다는 검사는 아니다.

모형은 logit p(source,context)=α_source+Δ[z_source]*(u_context-.5)다. source4/context4의 첫 라벨을0으로 고정해 각각8분할,총64분할을 비교한다. 각source의 n0,n1,k0,k1에서 k=k0+k1이고 t범위=max(0,k-n0)..min(n1,k)다.

logZ=logΣ_t C(n1,t)C(n0,k-t)exp(Δt).

실제 개별 정답패턴의 조건부 loglik는 Δk1-logZ다. 다른context분할 비교에 numerator조합계수를 넣지 않는다. 모든후보는 같은 사건과 source별N,k를 유지한다. Δ=0 기준점은 -logC(N,k)로 분할과 무관하다. gradient=k1-E[t]-Δ,Hessian=-Var[t]-1이다. .5ΣΔ² 벌점을 고정해 유한 최적값을 만든다. 조건부 학습은 부모 성향이 source내 일정한 모형에서만 소거하며 시간변화까지 해결하지 않는다.

선택 뒤 α는 실제 FIT의 k와 n0,n1에 대한 Bernoulli loglik-.5α²로 추정한다. 빈source는globalKT,UNKNOWNcontext는센터x=0,극단count도α벌점으로 유한화한다. HIDDEN count를 α/Δ/분할 선택에 쓰지 않는다. 정보없는source(k=0/N 또는 한context뿐)는 Δ 발견으로 세지 않는다.

## 계보·범위

B85는 절대 공동표,B86는 그분할 고정 상대보정,B87은 부모 대비 책임과Fisher정보 대용점수,B139는 제공부모의 실제우도였다. 이번 변경은 source총성공에 조건부해 절편 영향을 제거한 목적식과 일반 우도에서 부모를 공동학습하는 대조다. 조건부 로짓과 Fisher 비중심hypergeometric은 기존 수학이다.

근거: https://www.statsmodels.org/stable/generated/statsmodels.discrete.conditional_models.ConditionalLogit.html 및 https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nchypergeom_fisher.html 의 공식식·설명을 직접 확인했다. 조건부 절편 소거를 GLIM 발명으로 부르지 않는다.

## 대조·실행

CONDITIONAL 주 후보;PROFILE은 같은6계수모형·같은분할공간에서 α4와Δ2를 일반우도로 공동적합(.5전체계수제곱벌점). ABSOLUTE는2×2절대표4계수;FROZEN_ABS_PROFILE은절대선택분할의profile;SOURCE_KT,GLOBAL_KT,GLOBAL_CONDITIONAL(모든source가Δ공유),SEPARATE_CONDITIONAL(source별Δ),ADDITIVE(αsource와exactcontext추가효과)다. 조건부와profile의 최종α벌점은 같으나 목적식/학습절차는 다르며 모든차이를 conditioning 하나의 효과로 단정하지 않는다.

조건부64분할×2scalar,전역반응8분할×1scalar,개별반응8분할×4scalar,조건부/전역/개별 선택후α4씩12scalar,profile64+absolute64+additive1+frozenprofile1의130multiscalar 최적화다. 학습최적화310회,분할후보210개다. 빈source/성공0/실패0의고정αfixture3개×4source로12scalar검사도계상해총322최적화다. fixture는품질fit·재실행이아니다. 데이터·분할·ridge·문턱 수리0,각fit40Newton반복·20line search 한도와gradient≤1e-6이다.

State는source/context/literal의정수빈도표와공통문자빈도,학습된분할·Δ·α다. float절편/반응계수는scalar확률모형이며 의미embedding이 아니다. 저장비용을모두계상한다. Compose는원시빈도덧셈이며조건부우도자체의블록가법성은주장하지 않는다. B140의주소별1bit상한은승계하지 않는다.

FIT1200문서의실제context source target를파싱해literal빈도를만든다. 노출된HIDDEN400문서는모델동결후에만읽고전체원문2400기호를읽는다. 문자·공백·빈어절·EOS의합법확률은B140의G/K/prefix부품을재사용한다. 새context/source와미등록Unicode는기본G/KT복귀를사용한다. 알려진4source/4context의조합개발재생이며새단어·자연LM은아니다.

품질gate는CONDITIONAL이모든8대조보다최소.002BPC이득이다. 부모없이반응/분할을학습하는기계적검사와이품질gate를분리한다. PROFILE의점수가좋아도사후에주후보로승격하지 않는다. 패턴소거·동일기준점·정보없음·ridgeStationarity·FIT전용α복원·실제prefix·전체Unicode해석적질량을독립검산한다.

CPU1thread,main15/audit15/합30초,256MiB,폴더64MiB,본/감사각1회,cap재시도0. prepare를별도측정하고구현/레드팀/보고의미측정비용을0으로세지 않는다. GPU/유료/외부모델/자연fit·점수/새corpus/보호자료/B1160. 현재실행GOAL의작은CPU진단범위다.

품질실패는현재조건부선택경로를닫고자료나벌점수리로재시도하지 않는다. 부모없는학습이작동했다면학습계약을보존하고,원인과더강한대조를현재범위에서기록한다. 어떠한결과도자연채택·②완료·③시작·Transformer우위로승격하지 않는다.
