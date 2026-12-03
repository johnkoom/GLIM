# B116 새 공개문서에서 B115 동결 예측 검증

직전B115는 실제학습·전수감사·선택신호분해를완료한progress다. 전체GOAL의일반LM·독립검증을위한새작은공개자료CPU단위다. 직전B115의새corpus0은당시입력범위이며전체기본GOAL의공개새자료금지로확대해석하지않는다. 이번은CPU작은검증이며유료·GPU·대규모자원·보호평가·봉인해제·외부pretrained/teacher0이다.

LM장점은현재글자종성조건의전체합법후속관측공유와관측전정확접두부지원량에따른사용선택이새원문에서도손실을줄이는지다. 비트구조공유 → 관측전사용량 → 동결새문서전체품질 → 구조기여·총비용 → 통합·확대 → Transformer비교의한관문이다. 새문서검사통과만으로②전체완료/③진입/58고유성/장거리관계/속도/Transformer승리를선언하지않는다.

B115의CODEC/BASE_PARENT/BASE_SHARED/BASE_SUPPORT/MODEL과core/B114chain/B111R/encoder/closure를hash고정한다. R/S/count/support/gate/구간/tau/필드/상태를모두동결한다. 재학습·refit·평활/seed/지원구간수리0. Read/Credit/LegalOutput은B115계약을상속하되이번Credit갱신0,문서별history만원문순서로advance한다. EOS각문서1개.처음부터같은START로초기화한다. 평가본문에서장부쓰기나gate갱신없다.

자료는공개대한민국정책브리핑 www.korea.kr/news/policyNewsList.do?pageIndex=1~3 에실제로링크된policyNewsView.do?newsId=숫자URL이다. canonicalURL로중복제거후newsId내림차순,출처DOM검사에서미리열어본148973095는제외한다. 처음30URL까지동결후본문을수집한다. 목록페이지3개+본문최대30개,HTTP동시요청3,requesttimeout8초/retry0,응답당2MiB/총8MiB. 원본HTML/URL/응답hash/제외사유/순서를보존한다.목록은동적으로바뀔수있으므로실제로받은HTMLsnapshot을권위로삼는다.

점수전필터:기사의variety/info게시일이2026-09-01~2026-10-06,텍스트공공누리제1유형표시와해당아이콘,본문view_cont1개,추출원문500~8000글자,한글음절비율>=.3. 이미지·캡션·figure/imageWrap·영상·script/style/iframe/noscript/button를제외한다. 본문visibletext만사용해블록종료/br은줄바꿈,td/th는tab,빈행·행앞뒤HTML들여쓰기만정리하고다른문장부호/숫자/영어/비한글을지우지않는다. 제목·메뉴·저작권안내는모델입력밖이고본문내일반문장은전부유지한다.

기존노출TRAIN26(A/B)원문과새문서끼리정확공백정규화본문같음,길이80이상비공백문단완전일치,비공백문자5gram집합Jaccard>=.35를중복으로제외한다. 적격최초16문서를선택하며전체원문+EOS>=16000기호필수. 중복/길이/날짜필터는결과를보기전에고정한다. 미달시INPUT_INVALID로정지,URL추가/seed/문턱수리/문서채우기없다. 자료선택은확률·BPC·gate사용/지원량으로하지않는다. 같은발행처·유사이벤트·문체의잔여상관과전체과거GLIM자료독립성은이필터만으로입증하지않는다. 이번모델의FIT_A13와기존노출26에대한비중복및checkpoint동결을검사한다.

SOURCE/DOCUMENTS/선택메타/hash를잠근후R,FIXED50%,GLOBAL,B115SUPPORT를한번채점한다. 모델과자료freeze가before-score임을순차산출물로기록한다. 모든Unicode본문기호와각EOS를분모에포함하고문서별·support구간별손실을보고한다. PRIMARY는SUPPORT가R/FIXED/GLOBAL모두 .002BPC이상좋고16문서2000재표집seed11602에서매회최강대조를고른95%bit이득구간하한>0. 이seed/기준은새문서점수전에잠근다. 통과는이동결부품의새공개정책뉴스범위전이이며세계최초·전장르·모든과거독립·단계②완료가아니다. 실패하면현재범위의실패로보존하고같은문서에서수리재평가0이다. B115등록실패는소급변경하지않는다.

독립감사는별도stream HTML추출과출처조건/전체중복선택을재구성하고문서freeze·code/model hash불변을검사한다. 별도Unicode R/state/count/field/chain/support/혼합구현으로모든관측확률·구간·문서/전체손실·CI·관문을대조한다. R/S/count의학습재생은하지않고동결파일을독립Unicode로복원한다. 사전최초active history3개에서전11172음절양수·Han질량·비한글/EOS불변확인. 원주작성자의별도구현감사와기존한명레드팀읽기검토를구분한다.

PREP30초+SCORE15초+AUDIT15초누적60초/CPU1thread256MiB. 네트워크동시요청3은준비I/O범위이며학습병렬GPU는없다. 원문최대16*8000+16EOS기호. 모든child실패포함WATCH과금/상한시자동재시작증액0. 사전출처탐색HTTP4요청의별도비용은정확계측부재를기록하고이번WATCH에포함된것으로표현하지않는다. 새공개자료본문16문서의사용범위만진행한다. 전체LM속도/전력/비용우위는미측정이다.

①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%·전체GOAL활성.

출처 규칙 보강: URL순서는동시요청완료순서와무관하다. 목록요청실패는전체준비중단,기사HTTP/UTF8/파싱실패는기록후제외하며16문서입력관문을그대로적용한다. 자동redirect를금지해각등록URL에최대1HTTP요청,Accept-Encoding identity를요청하고압축응답은지원하지않아제외한다.8MiB는identity HTTP응답entity의누적본문byte이며헤더/통신packet측정이아니다. 동시read할당도누적byte상한을넘지않게예약한다. 입력미달/준비자원중단은품질실패로바꾸지않는다. 신규문서중복검사는정렬순서에서앞서선택된문서와비교한다.
