# 공동 관계의 전체 우도 학습 core

직전125셀kernel은실제Read/gradient동치를검증했으므로PROGRESS다. 이번은그gradient를실제12계수최적화에연결하는CPU학습core검사다.자연학습이나점수실행이아니다. 과거780초/512MiB 자연 one-shot의승인을재사용하지않는다.

기존frozen lexical R,codec,kernel을재사용한다.관계12개·R전체Unicode/EOS·cell분할은고정한다.새bit/조건/prior/혼합탐색0이다.학습목적은전체조건부negative log likelihood+lambda1의L2이며theta범위각[-2,2],zero초기화,L-BFGS-B최대200iteration,gtol1e-10/ftol1e-14다.실제글자/종료를관측할때의공동loss전체를쓰는수식이며first-character나부분head목적이아니다.

고정수학입력은이전kernel의빈source와(C,V,T)=(j,j,j),j=0..3의4source다.4source의관측count는source0:24/source1:8/ordinal11171:4/EOS:20/공백:8,빈source는source0:2/EOS:4/공백:2다.총72weighted조건부관측이다.이것은실제원문sequence가아니므로BPC/문서전이로해석하지않는다.표현·source역할·관계언어는공급된것이며자동관계발견이아니다. 외부teacher/새말뭉치가없다.

학습core는joint셀의정규화와observed phi를packed mask/mass로저장한다.같은mask의비한글/EOS와other-Han질량은score0이므로합산하되관측R확률은각각유지한다.모든셀score는4096고정mask lookup으로만들고전체row별Z와expectation을계산한다.12scalar계수는glyph별embedding이아니다.동일정보의자모로동치계산가능하다.

강한독립대조는Unicode field분해로11172글자를직접열거한parent mass/관측feature의목적식을따로구성하고같은zero초기화에서별도로최적화하는것이다.계수최대차<1e-5,목적차<1e-8,초기목적보다최종목적이낮음,양쪽최적화의convex box gap<1e-5nat를검사한다. gap은gradient선형하한으로f(theta)-f(opt)의상한을계산한것이며언어일반화증거가아니다.고정theta에서학습core의loss/gradient를기존kernel과1e-10이내대조한다.데이터를보고lambda/bounds/optimizer/문턱을바꾸지않는다.

성공하면실제학습core/계수를보존하고문서분리자연driver와강한고정구조공유대조의실행계약을준비한다.미구현driver/OOF부모/미노출평가를완료상자로취급하지않는다.실패는IMPLEMENTATION_MISMATCH또는INCONCLUSIVE_OPTIMIZER_CERTIFICATE로닫으며자동재시도0이다.같은synthetic목적의하이퍼파라미터수리는이어가지않는다.

CPU1회30초/256MiB,math context2·weighted관측72·fit2(nativecell/Unicode oracle)·최대200iteration각·조건12고정,artifact8MiB/log2MiB. 코드/모델/기존부품/입력START hash동결. 자연raw원문/자연quality/parent fit/GPU/외부pretrained0.준비·보고·전력은미측정이다.

①100%(4/4),②83%(5/6),③~⑥0%·대기.최종goal유지.
