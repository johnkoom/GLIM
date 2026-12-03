# 전체 문서 역방향 미분 준비

상태 PREPARED_NOT_RUN. 이번 작업은 읽기·수학·소스 준비와정적검사다. 자연실행재개·fit·gradient실행을하지않는다. 시간제한으로끝난원래실험과source는보존한다.

## 확인된 비용과 미확인 원인

원래첫fit은80초상한에서끝났고iteration로그가없다. 실제gradient평가횟수와세부시간은미확인이다. 원래source는각관측에29×317민감도와임시행렬을계산한다. 이는코드에서확인한연산형태다. 이것이80초의몇퍼센트를차지했는지측정하지않았으므로이번소스를검증된병목해결이라고부르지않는다.

## 같은 예측과 전체 오차

관측직전기억분포b,29합법출력확률s,부모점p,Read혼합rho에대해e=rho*p+(1-rho)*s, q=b·e, c=b*e/q다. 한글관측후b_next=(1-eta)*c+eta*delta_j,비한글후b_next=c다. 목적은문서전체의-sum(log2(q))와동일ridge다. 출력·기억상태·계수317·관측순서·부모·관계표·학습목적은바꾸지않는다.

문서종료시미래state의adjoint a=0이다. 역순각위치에서dL/deta=a·(delta_j-c), adjoint_c=(1-eta)*a이며비한글에서는adjoint_c=a다. z=b*e에대해adjoint_z=(adjoint_c-dot(adjoint_c,c)-1/ln(2))/q다. 따라서adjoint_e=b*adjoint_z, adjoint_b=e*adjoint_z, dL/drho=dot(adjoint_e,p-s)다. Read/Write logistic과관측feature를통해317계수gradient를누적한다. 다음역순위치로adjoint_b를전달한다.

관측feature는동결된원문이므로미분대상이아니다. 과거2관측만Read/Write의feature로쓰는기존정의는유지한다. Credit은문서의모든미래오차를전달한다. 역순반복을8글자나몇어절에서자르지않으며현재관측의Write가미래예측에미치는효과를삭제하지않는다.

## 계산 변화와 검증 조건

원래각시점의29×317미분전파를29개state의역방향adjoint와317계수의gradient누적으로바꾼다. 산술형태는O(T*29*317)에서O(T*(29+317))로줄어든다. 원문feature생성·배열호출·원래13문서입력·반복optimizer비용은남는다. 실제실행시간비는아직미측정이다.

대신문서전체의b/c와몇스칼라를저장한다. b/c수치payload는문서최대4096관측에서2×29×4096×8=1,900,544bytes(약1.81MiB)다. 원문records·파이썬frame객체·다른배열·allocator·공유부모는이값에포함되지않는다. 역방향연산은일반적인확률상태학습부품이며GLIM전용발명주장이아니다. 이부품의역할은GLIM비트조건에대한전체문서학습을관측범위를줄이지않고실행가능하게하는것이다.

필요한검산은원래완전문서forward sensitivity의전체317gradient와loss일치,학습Write/고정Write모드·비한글·EOS·문서초기화·긴미래Write영향,수치안정성,같은입력의계측이다. 통과하더라도원래자연판을자동재실행하지않는다. 자연부하의비용/품질은별도계약으로확인해야한다.

현재①100%(4/4),②83%(5/6),③~⑥각0%·대기. 새자연품질·구조이점·Transformer비교없음.
