# 다중 위치 필드 관계의 joint cell kernel 실행

기준은 이전 CANDIDATE_CONTRACT.md이며 이 계약은 그 kernel을 실제 구현·검증하는 범위다. 이전 저장 자연 통계 감사는 비교 단위와 후보를 바꾼 증거를 남겼으므로 PROGRESS다. 일반 LM·자연 관계 학습을 완료했다는 뜻은 아니다.

입력은 기존 CODEC/PARENT/MODEL_FREEZE, 기존 frozen joint parent adapter 및 원래 scalar/state source다. 자연 raw document read/parent fit/관계계수 학습0이다. parent는 빈 상태에서 source glyph를 관측한 synthetic state의 동결 R분포다. source는빈목록 또는 (C,V,T)=(j,j,j),j=0..3의합법4glyph다. 위치관계는끝에서1~4의같은C/V/T,총12개다. theta4개는zero, (+.25,-.25)교대12개, 모두+.25, 모두-.25다. tuning/seed탐색0이다.

native부분필드로 source값을최대5범주씩분리하고,세필드의joint셀cardinality와parent의joint mass를만든다. background×cardinality와sparse extra의합이며독립field확률곱이아니다. tail은전체비한글/종료질량이다. score가셀내상수임을이용해전체Z와기울기를계산한다. 부모view구성/로드/셀컴파일은WATCH에포함한다. 같은정보의강한직접대조는Unicode field분해로11172음을전부열거한전체Q/Z/expectation이다. 같은R/같은theta를사용한다.

성공문턱은8source/theta경로의Z·전체Han확률·phi expectation·loss gradient가직접열거와1e-12이내,전체질량1/양수지원,theta0와빈source의R복귀,셀≤125와cardinality합11172,비한글/종료확률과tail정규화,within-cell R odds불변과nonzero theta의cross-cell odds변경이다. finite difference는epsilon1e-5,expectation오차<1e-8이다. 새수치문턱은실행전에고정한다. 확률은float64이며수학적정확집계와수치오차를구분한다.

최대125는4개 source가각필드에만드는최대4구체값+나머지값의joint분할에서나온다. actual현재subset/field조건은고정이며언어학습하지않는다. 맞는결과는공동Read/gradient를작은정규화집단으로계산할수있다는범위다. 속도·저장·전력/native고유이점·자연품질을이실행의성공조건으로세지않는다.계수값은제공되며실제학습/단어전이/의미발견0이다.

가장가까운B68/B58/B52는mate쌍질량보존, B114는종성별conditionalchain, B142는두glyph C반응이다. 이번은현재prefix4위치·출력3필드의관계에따라전체Unicode공동분포의질량을바꾸는joint정규화kernel이다. raw 문서쌍정렬/bank를반복하지않고기존강한R·코덱을재사용한다. 범용log-linear모형·공동집계자체의첫발명은주장하지않는다.

통과하면kernel/gradient를보존하고관측전문서분리학습·강한고정구조공유대조·미노출전체원문계약준비로이동한다. 새자연실험/GPU/규모확대허가는아니다. 실패면IMPLEMENTATION_MISMATCH로닫는다.동일코드자동재실행0이다.동결부모원래학습비용/준비문서/전력은미측정이며전체LM비용으로대체하지않는다.

CPU자식1회30초/256MiB,source2×theta4=8case,부모1개/합법glyph11172/관계12/각case최대125셀,finite difference총96좌표대조,최적화0,artifact8MiB/log2MiB. START에코드·계약·입력·재사용부품hash를동결한다. 자연원문/새말뭉치/GPU/외부pretrained0.

①100%(4/4),②83%(5/6),③~⑥0%·대기. 비율은체크리스트다.
