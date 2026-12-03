# indexed 준비 경로의 자연 개발 — 새 승인 대기

기존600초 판은 TIME_CAP으로 끝났으며 승인소진/원본을 보존한다. 이번 실행은 새 승인 대상이다. 관계/목표/자료/규제/seed/문턱을 바꾸지 않고 준비와조회 실행경로만 변경한다. 목적은 같은12부분관계 학습이 강한 대조를 실제 개발 문서에서 이기는지 완결된 판별을 얻는 것이다.

입력은 기존 노출 A13/20694기호와B13/24040기호, 기존 NPZ SHA256 `6e2d3d4eee6113afc12bc756a5811d3ea2d68f765dee2190d464d2791d7e543f`다. 새 자료/보호 평가/GPU/유료/외부 pretrained/봉인 해제 없음. 이전 계약의 ID/loader를 그대로 재사용한다. 이 loader를 이번 준비에서 자연 자료에 실행하지 않았다.

NATIVE12/JAMO12/SHUFFLE12/LAST3/HAN1 각각1회 총5fit. 각문서를제외한R에서 전체원문 loss, ridge1/bound2/zero, 최대200갱신/40backtrack, 종료gap1e-7, 인증gap1e-5 유지. SHUFFLE seed20261011 하나. FIT뒤fullA부모/FIXED/계수/codec/입력을동결하고B의글자/경계/비한글/EOS를모두채점한다. JAMO rowbit차이1e-9 이내를검사한다. canonical비트 내부field동일성을사용하며 글자임베딩은없다. 관계 역할은사전제공이다.

NATIVE가 R/FIXED/LAST/HAN/SHUFFLE보다 각각0.002BPC 이상 좋고, 문서 재표집2000회seed20261012의최강대조이득2.5%하한>0이면 개발LIMITED_SIGNAL이다. JAMO는같은정보계산/비용대조이며품질승리문턱에넣지않는다. 개발자료는노출되어있으므로미노출일반화/Transformer승리로승격하지않는다.

CPUchild1/BLASthread1, 총wall600초/working set512MiB, artifact64MiB/log8MiB, fit5, 단일후보/seed, 한번/자동재실행없음. 문서별index준비/학습/query진행을 PHASES에즉시flush한다. fit와model/score를관문전에저장한다. 시간/메모리/저장cap이면INCONCLUSIVE로끝내며원본을보존한다. 준비/학습/저장/reload/query/audit·child총wall/peak/bytes를보고한다. 강한 최적화 표현비용비교/전력우위를주장하지않는다.

정상완료품질미달이면NO_GAIN_IN_SCOPE로이관계후보를종료한다. 같은seed/ridge/역할의작은수리반복없음. 개발통과면동결후미노출단어군·문서/강한실행비용계약으로이동한다. 어느경우도전체GOAL완료나stage②완료로자동승격하지않는다.

승인후명령: `python development_watch.py --approved-development`. 새output `_glim_indexed_relations_natural_development_20261012`가이미있으면중단한다. 기존TIME_CAP output을건드리지않는다.
