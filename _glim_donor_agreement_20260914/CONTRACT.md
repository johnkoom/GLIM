# 독립 문서 집단의 후속 일치도를 쓰는 공유 선택기

2026-09-14 사용자 ㄱㄱ: 여러문서에서 반복되는후속관계를 근거로 문맥별공유부품선택.
glim-experiment 적용. 기존 공유7후보(BASE/6필드제거)의 확률식은 고정하고,
정확문맥ID 대신 입력에서계산되는 공유특징→예측손실개선 관계를 학습한다.
새수학/GLIM고유발명/압축성공 주장은없다. 봉인suffix/quotient/AREM 등의재실행없음.

데이터:
- FIT은 기존 _glim_relation_replication_20260912/TRAIN.jsonl 51문서66,248자.
  SHA256=76104c285640e6a8c7f8abf9bc3674cb78b1688f4f61acffe6a7cd2ae50cdcd5.
- TEST는 NIKL_NEWSPAPER_2025_v1.0.zip의 NIRW2500000001.json에서새전체문서선정.
  member SHA256=9a1fb14a8c7d4e765c47b639ccc1610596eed3d805ef32f62090f437456506af.
- 이전selector6파일,soft/pair/residual/progress_gate/progress_relation/replication의
  TRAIN/CAL/TEST 문서ID 및 정확문단을 모두제외. 각문서0<N<=8192자.
  원래순회순에서 SHA256('donor-agreement-98001:'+내용해시)%5==0인문서를채택,
  전체문서누적>=16,384자에서종료(상한24,576자), 선택간정확문단중복제외.
- 원문정규화/HTML제거/문단합치기없음. 전체Unicode scalar/EOS, 기존CAL/TEST재평가없음.
- prepare가새TEST를작성하고 주학습은 MODEL_LOCK 이후처음파싱. 새TEST는이번연속연구의
  지정제외문서와겹치지않는다는뜻이며 모든역사적파일의미노출을주장하지않음.

후보확률은 sharing_exception의 P0(8균등prior)/P1(16)/P2(beta)와
각6필드그룹-자기문맥 donor G(32 P1 prior)를 그대로사용. 비HH는모두BASE.
자기카운트/전역/한문자/두문자/부분주소의완성공동카운트를보존한다.

OOF 및 특징:
- FIT문서ID를 SHA256('donor-fit-98002|'+ID)순으로정렬. index%2=validation fold.
- 각OOF분포는반대fold만학습. 그학습문서들은 index//2%2로두집단A/B로분리한다.
  전체FIT재학습에서는 index%2로A/B분리. 어떤경우에도특징계산에validation/TEST정답없음.
- 문맥h의역할d를제거한그룹에서 h자신의출력을빼 donor A/B를만든다.
  N_A,N_B는그집단의donor사건수. 한집단이라도N<4이면일치도bin0(자료부족).
- 그외 일치도=sum_y min(countA(y)/N_A,countB(y)/N_B), 완성출력교집합집계.
  <.25 bin1, [.25,.5) bin2, >=.5 bin3. smoothing으로일치도를높이지않는다.
- 자기문맥지원bin:0/1~3/4~15/16+; donor합계지원bin:0/1~7/8~31/32+.
- SUPPORT 특징=(d,자기지원bin,donor지원bin), AGREEMENT는여기에일치도bin추가.
  역할0..5, 특징공간각96/384cell. 문맥문자ID는셀키에넣지않는다.

Credit와선택:
1. beta4/16/64 중 BASE OOF전체사건손실최소선택. 동률1e-9bits는작은beta.
2. 각beta/후보d의 OOF사건에서 실제절약bits=BASE loss-SHARE_d loss를각특징cell/문서별로누적.
3. cell은관측>=32사건,>=4문서,그중2/3이상문서에서순절약>1e-9일때사용가능.
   score=총절약bits/(사건수+64), score>0 필수. 나머지score0.
4. 질의시6후보의특징cellscore최대인공유를선택;전부0이면BASE. 동률1e-12는작은d.
5. GLOBAL은7후보의 OOF전체손실최소하나. EXACT는h별OOF 4사건/2문서이상에서
   절약>2bits인최선공유를선택;그외BASE. 정확h미관측이면BASE.
6. 비교 BASE/GLOBAL/EXACT/SUPPORT/AGREEMENT. 모든선택을FIT에서잠근후새TEST평가.
   특징구간/문서일치문턱/후보수/seed를TEST보고변경하지않음.

State/Write: 기존카운트3집단(full,A,B),특징cell별문서별손실/지원통계,잠긴선택score.
Compose: 고정문단/주소의카운트는합산가능. 임의shard의선택표합이전역최적이라는주장없음.
Read: query부품별donor일치/지원으로선택. Credit은OOF오류,LegalOutput은고정합법7분포중하나.
진단은원래장부와공유장부둘다저장하므로저장감소/연산우위는판정하지않음.

기준:
- 원문 BPC=글자loss/원문글자수; EOS는별도. 전체문서/비한글/미등록출력포함.
- AGREEMENT가BASE보다>=.01BPC, SUPPORT보다>=.005BPC좋으면 LIMITED_SIGNAL_COMPONENT.
  둘중미달이면NO_GAIN_IN_SCOPE. GLOBAL/EXACT도병기. 표현SHUFFLE/자모독립학습우위로해석금지.
- 새TEST조건부문맥단위seen/unseen FIT와적용사건/문서별효과를고정출력.
- 독립확률/OOF셀/선택/문서점수불일치는IMPLEMENTATION_MISMATCH.
- 새독립문서한분할의부품결과이며②새주채택완료/③진입으로자동승격하지않음.

자원: prepare512MiB/30초, run와audit각256MiB/각90초. 오류수정포함누적240초.
watchdog강제,나머지30초는오류수정만. GPU/외부모델/유료사용없음.
검증: 독립 원문 Counter/Unicode역할주소/양수확률식으로9상태,일치도특징,
OOF셀Credit/선택/모든TEST확률과점수를재계산한다. run함수재사용없음.
입력/encoder/목표/기존코드/계약/학습코드hash고정. 이전결과파일불변.
①100%,②83%,③~⑥0%유지.
