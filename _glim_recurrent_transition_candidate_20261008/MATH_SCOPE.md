# 구현한 식의 성질과 아직 검증하지 않은 것

## 전이의 정의역

valid가 검사하는 tree는 유한 깊이이며 모든 leaf의 to가0..K−1에 있다. 각 internal node는 입력 code의 한 bit로zero/one 중하나를 선택한다. 따라서 모든 width bit code와 q에 대해δ(q,code)가정의된다. 학습에서아직보지못한정확glyph/prefix라는이유만으로공통fallback에진입하는분기가없다.

이 성질은추론값의정의에관한성질이다. 같은condition을공유하는새glyph가자연어에서같은관계작용을한다는증명은아니다. 느슨한상태공유가도리어다른관계를섞을수있다. 새algorithm이이런관계를잘보존한다고주장하려면독립문서손실과전이coverage를검사해야한다.

## 출력의정규화

q의count n_c≥0, 합N, prediction-time prior p0C가19개C에서질량1인경우,

`sum_c (n_c +64p0C(c))/(N+64)=1`.

V|C,T|CV도합법conditional분포이고R_H가R의한글총질량이면,

`sum_Han (R_y+R_H pC pV|C pT|CV)/2 = R_H`.

비한글/EOS를기존R로유지하면전체질량도1이다. qcount0일때는caller의fixed분포전체로복귀한다. 정규화된부모·phase detector·query별priorC와tail을정확하게공급해야한다는조건이다. 지금learner.py는actualobservedrow의scalar식만구현했다. 모든19C/11172출력·전체Unicode에서caller가이조건을지키는지아직검산하지않았다.

## 관측시점

rollout은현재state를저장하고observed_code로afterstate를계산한다. emission_counts/credit은저장된currentstate에서현재C를센다. frozen_loss는probability를계산한뒤route로state를갱신한다. source에서정한시점은q_t에서y_t예측후δ(q_t,y_t)다.

실제prefix/suffix불변검사·정답blind query·parent state재생·캐시row정합은실행하지않았다. ASTpass가이것들을증명하지않는다.

## 학습증거의범위

문서별count를뺀emission은동일문서의목표count를직접prior에넣는것을막는다. 다만δ편집·bit shortlist·반복선택은같은문서의Credit을보고진행한다. 따라서graph는이미그문서의답을선택증거로사용했다. 이것은개발학습이며candidate독립OOF점수가아니다.

별도CONF도반복노출개발자료다. 최종단계②증거는동결후미노출문서·입력단어군으로남겨야한다. 개발상한을작게정한것만으로과적합이나자연전이를해결했다고말하지않는다.

## 보존할비교

ROOT/CONST는같은output부품에서q가하나인대조다. ONE_STEP은q갱신시이전q를읽지않는대조다. 부모FIXED와이전강한단순모델도전체원문에서비교한다. 같은upperbound의native/JAMO/SHUFFLE는실제지원·guard수·q도달비율·count재사용이달라질수있다.

q≤4의정보량상한은2bit지만현재Python객체의물리적공간은2bit가아니다. 부모·codec·trees·counts·rawrows·변환·색인을모두포함한총비용은아직측정하지않았다. 정보동등성·AST성공·rawcode사용을속도우위로바꾸지않는다.
