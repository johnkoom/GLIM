# B105 후보
 — 강한 기준 위에서 부품별 증거 공유로 선택을 학습한다

상태: 수학·비교 설계만. B105 코드/fit/새DIAG점수0. B104를성공으로재판정하거나cap를재개하지않는다. B104결과에근거한새모델변경이며동일노브/seed반복이아니다.

## LM에서 기대하는 장점과 순차 연결

같은 초성·중성·종성 관계에서 발생한 선택오차를 서로다른어절에공유해, 적은 관측으로 문맥에맞는 조립을 고른다. 단어별임베딩을만들지않고 canonical필드관계가 Credit의합산단위를정한다. 글자→합법부품조립→관측오차공유→문맥선택→전체원문품질의 단계② 연결이다. 실제58배치가자모보다빠름/작음을별도입증한설계는아니다.

B104에서 강한FIXED의gate/COPY/validGEN질량을맞춘동결JOINT가FIT+14.148337bit였다. 그러나비복사71행의늘리는방향Credit는125상태별최대2문서만지지했다. 상태합산에서는7연산에3문서이상지지가있다. 새질문은 전역연산선호를보정하는것으로충분한가, 아니면 여러상태에공유하는더넓은부품관계가추가예측을하는가다. 부호반전/3문서관문을낮추는것이아니다.

## 고정과 실제 변경

B99 GATE_FIXED의π(2082계수), B96후보/합법출력/엄격과거source, B98 FIT R LODO 및 기존D, B100 TRUE/SHUFFLE causal필드관계를불변으로읽는다. FIT13문서4718행20694기호, 기존노출DIAG13문서5664행24040기호만후보범위다. 보호CAL/TEST/HOLDOUT, B93 동일EVAL, 새corpus/GPU/외부모델/교사/유료0.

바꾸는것은 강한FIXED 전역선호 위에서 matched상대선택잔차를실제로학습하는모델및목적이다. B102는SHARED 기준에서학습한잔차이고 B104는그동결선택을FIXED질량으로읽었을뿐이므로 이번학습과다르다. 기존글자의내부비트를의미embedding으로바꾸지않는다. 역할위치/조립프로그램은제공됐고그자체의의미역할발견은이번주장이아니다.

## 실제 Read와 Credit

행r의valid후보집합V_r, FIXED conditional GEN분포ρ_F, valid총량v_F를쓴다. 새점수τ_rj에대해 `q_rj = V_rj * ρ_Fj * exp(τ_rj) / sum_k(V_rk * ρ_Fk * exp(τ_rk))`다. 빈V는0이다. valid각후보질량은 `GG_F*v_F*q_rj`, invalid는원래FIXED질량그대로이며R로돌린다. NONE/COPY/GEN합과valid/invalid총량이모든arm에서같다. 동일출력의모든latent질량은합산한다. zeroτ는원래FIXED 전체우도와같아야한다.

원문우도는 `logaddexp(R_r+log(FIXED_fallback_r), bd_r+log(COPY_hit_r+GG_F*v_F*sum(q_rj*hit_rj)))`다. 관측GEN posterior의각latent p_rj 및그합pG_r를계산하고 `g_rj=q_rj*pG_r-p_rj`를 점수τ의미분으로쓴다. 정답은과거조건/후보를만든뒤FIT Credit에만읽는다. raw미분부호를최종성공관문으로쓰지않는다.

State는동결부모/π와relation잔차계수다. Write는원문오차로공유점수계수를갱신한다. Compose는기존field교체/span조립2072호출이다. Read는위matched조건부분포다. Credit는g를공유feature로합산한다. LegalOutput는원래합법후보/COPY/fallback/경계분포의정규화보존이다. 코드만있다고학습/합법성검증이완료됐다고하지않는다.

공유 입도/관계 feature는 이번 비교에서 사전 고정한다. 원문에서 배울 것은 그 feature의 선택점수다. 공유단위 자체를 자동발견하거나 의미역할을 발견하는 학습기라고 하지 않는다.

## 같은 기준에서 비교할 다섯 학습 모델

모든모델에global operator보정β37을포함한다. 원래정체성/거리별π_F는동결한다.

| 모델 | 관계 점수의 공유 단위 | 명목 계수 |
|---|---|---:|
| GLOBAL_OPERATOR | 연산별β만 | 37 |
| FIELD_RELATION | 한필드의source/donor/제3문맥 등식분할5종, 초·중·종별합산 | 37+37×3×5=592 |
| FIELD_SHUFFLE | 동일모델에B100섞은필드관계 | 592 |
| ADDITIVE_PAIR_MASK | 기존각쌍의3필드등식mask8종×3채널합산 | 37+888=925 |
| JOINT125 | 세필드5종관계를동시에묶은125상태 | 37+4625=4662 |

한필드의5종은 모두다름/source=donor만/source=query만/donor=query만/모두같음이다. FIELD는다른두필드의상태가달라도같은해당필드관계의Credit를모은다. 기존ADDITIVE는각쌍에대해세필드의일치mask를묶었다. 따라서단순히기존ADDITIVE이름을바꾸는것이아니다. FIELD가어떤상호작용은잃는다는표현제약도대조해야한다.

관계NULL이면각관계잔차0, globalβ는유지한다. 계수의중복/gauge가있어명목개수는독립자유도나총LM크기와같지않다. 실제projection/rank/동치와저장byte를기록한다. SHUFFLE은같은출력/valid/hit을유지하는B100관계절제이며통계빈도까지완벽하게맞춘대조라고하지않는다. SAME정보JAMO 비교는아직필요한후속구조소유권/총비용질문으로남는다.

## 목적과 공통 벌점

모든arm의실제합친점수τ=global+relation에같은functional벌점을적용한다. 사전계획은 `P = (1/(2*n_FIT))*sum_r Var_{q_FIXED,valid}(τ_rj)`다. q_FIXED는동결valid조건부ρ_F다. 빈valid행의벌점0. λ=1, 서로다른모델에서같은τ함수는같은벌점을받는다. 별도희귀상태shrink/빈도문턱/λ탐색을추가하지않는다.

전체목적은FIT원문음의log우도(수치안정을위한동결BASE뺄셈가능)+P다. 벌점은이전B100의모든후보균등score벌점과다르므로prior변경을명시한다. 새벌점은가중평균분산이고B100은후보별제곱합이므로가중치뿐아니라규모도다르다. 같은숫자λ1을같은정규화강도로해석하지않는다. 이선택은실행전에고정하고결과후λ를조정하지않는다. 다섯arm은모두이같은새목적을쓰며복합변경의효과를GLIM58만의성과로말하지않는다. penalty미분은행별q_FIXED 평균을빼는정확quadratic미분이며실제독립FD로확인한다.

## 실행 구현에 필요한 정확 합산

37연산×126상태(NULL포함)의같은점수key로valid/hit의ρ_F질량을합친희소V/H를컴파일한다. NULL을연산별로보존해야globalβ가작동하므로B101의NULL을한고정zero질량으로합친코드를그대로재사용하면안된다. field/기존pair-mask/global은동일4662점수공간의선형projection으로표현한다.

`S=V@exp(τ)`, `T=H@exp(τ)`, valid정답비율T/S와fixedvalid총량으로Read를계산한다. P는 `M=V/v_F`를쓴 `sum(M@(τ²) - (M@τ)²)/(2*n)`로같은함수를계산한다. 미분은공유공간에서합산한뒤각projection전치로모델계수에돌린다. 전체원시dense후보식과각projection의우도/미분/벌점/zero를독립대조해야한다. 미관측그룹이나동일출력을정답예측표로새로주입하지않는다.

## 실행·채점 전 확정할 관문과 비용

후보bounded 계획은CPU child60초(main30+audit30)/512MiB/thread1다. 현재는미실행설계이며코드/실제입력/가설/관문/자원LOCK을실행전에확정한다. 준비·컴파일·학습·점수·모델동결·파일/hash·모든실패·독립감사를child장부에포함한다. 코드작성/보고서작성시간은별도다. 기존B10430초cap를늘리지않는다.

공통초기0, seed10001, λ1, 사전solver설정(L-BFGS-B gtol.001/ftol2.22e-16/maxiter10000/maxfun30000)을변경하지않는다. 저장rawgradient≤.001과독립FIT우도/미분인증이필요하며전역최적성은주장하지않는다. cap/메모리/수렴미달이면그상태를보존하고새품질채점을성공으로쓰지않는다. 결과를본뒤학습완료기준을낮추지않는다.

전5모델이동결·인증된경우에만단회DIAG전체원문품질을채점한다. primary후보는FIELD_TRUE다. FIXED/GLOBAL_OPERATOR/FIELD_SHUFFLE 각각에전체손실≥1bit절약및사전문서bootstrap1000/seed10001의95%하한>0을요구한다. 생성비복사20행/5문서지원과선택층/다른층/미등록층을모두보고한다. ADDITIVE/JOINT 비교는공유입도의장단점진단이며FIELD가그둘보다확실히좋지않으면최적입도/전체상호작용우위를주장하지않는다.

이DIAG는이미노출된개발자료다. 새모델단회개발비교를독립시험·새문서일반화로승격하지않는다. 실제결과로seed/λ/입도/문턱을골라같은DIAG를다시맞추지않는다. 학습인증은되었지만품질출력전cap가끝나면미완료를보존하고새bounded동결점수계약을구체화한다.

전체예측/문서분해/동결hash/후보별정규화/같은COPY·valid총량/원시gradient/projection/FD를독립검산한다. 선택가능계수수가줄었다고전체저장·추론·학습비용이줄었다고하지않는다. 부모장부/후보공간/featurecompile/예외/working set까지실제범위별비용을남긴다. 전력은미측정으로둔다.

## 순차 위치

①100%,②83%(5/6),③~⑥0%·대기,최종목표0%·goal활성. 이번새설계는관계증거의공유단위가어떤자연예측차이를만드는지확인할후속이다. 코드구현이나FIT신호만으로단계②완료/통합후보채택/Transformer승리를선언하지않는다.


실행 전 구현 확정: kind 이름과순서는 GLOBAL_OPERATOR/FIELD_RELATION/ADDITIVE_PAIR_MASK/JOINT125/FIELD_SHUFFLE이며FIELD_RELATION이primary다. 초기0/solver/λ1를고정한다. 같은score의valid/hit질량을4662공간에서합산하고행별log(valid질량)+score 최대값으로지수를안정화한다. NULL은126번째상태를연산별보존한다. penalty는같은실제score의고정valid 조건부가중분산이며B100제곱합과강도동일성이아니다.

모델완료마다MODEL 및FIT점수를atomic저장하고20iteration마다부분checkpoint를남긴다. 자원중단뒤main재시작0. 저장완료모델과마지막checkpoint만남은audit30초에서독립FIT검산한다. 미저장후속작업이없었다고주장하지않는다. 전체5인증/동결이없으면DIAG성과를평가하지않는다. 독립감사는dense후보별score/정규화/벌점/전체FIT gradient/projection/zero 및고정32FIT행의상위절대미분8좌표FD,빈valid행을검산한다. FD좌표선택은수치검산이며품질/모델선택이아니다. 실제DIAG파일·완료RESULT가있을때만전체DIAG/층별차이/문서CI/관문을별도fsum으로검산한다. 부분범위PASS를학습완료나품질PASS로쓰지않는다.

main30+audit30/누적60초512MiB thread1,watch의종료후lifetime peak/time확인과audit모든시도누적을유지한다. 코드작성/보고서/manifest정리는child실행비용과구별한다. source/contract/inputLOCK을실행전에고정한다. 목표단계②83%/나머지대기를유지한다.


최종 종료 조건: optimizer success와저장rawgradient≤.001을둘다요구한다. rawgradient인증과optimizer상태를모델/AUDIT에서별도표시하며동결학습인증은둘의결합이다. 독립품질감사는모든예측모델·대조목록의정확집합과전체metric목록을확인해누락을잡는다.
