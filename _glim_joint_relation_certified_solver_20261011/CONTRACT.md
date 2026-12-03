# 학습 core의 종료 검증·진단 보존 수정

직전 실행의 certificate 미달과 진단 결손은 다음 구현을 바꾼 증거이므로 PROGRESS다. 이 작업은 구현 수정이며 새 언어 가설/품질 실험이 아니다. 원래 ERROR/INCONCLUSIVE와 START·소스·로그를 그대로 보존한다. 원래 코드를 재실행하거나 실패 당시 숫자를 복구했다고 하지 않는다.

입력·모델·ridge1·bound2·72수학관측·12관계·zero초기화·통과 gap<1e-5nat를 유지한다. old check의 fit 전 데이터 준비 AST만 재사용한다. 원래 fit/검증/저장은 실행하지 않는다. 부모 fit/자연 raw/자연 평가/GPU0이다.

변경은 동일 convex목적의 Hessian을 사용한 projected damped Newton과 기록 순서다. theta-independent R상수는 line search에서 분리하지만 전체 목적과gradient는원래와같다. 종료는라이브러리success표시대신convex box gap≤1e-7nat로정한다. 통과문턱을낮추는것이아니다. max200iteration·각40backtrack·Armijo1e-4·float64 roundoff32epsilon를고정한다. Newton방향의projected descent가없으면projected gradient방향으로복귀한다. bound2와ridge1은변경하지않는다.

fit2개는native joint cell과독립Unicode full-enumeration의같은목적이다. 매iteration의계수/gradient/gap/경계/목적을JSONL로flush하고각fit결과를관문보다먼저저장한다. 그래서실패도수치보존한다. 고정자료나계수를선택하거나목적을개선하는실험으로이름붙이지않는다.

검증은Hessian을고정zero/교대theta에서기존gradient의central finite difference(epsilon1e-5,최대차<1e-7)와대조하고,원래loss/gradient를1e-10이내대조한다. fit결과의native/Unicode계수차<1e-5·목적차<1e-8·각boxgap<1e-5nat·초기목적대비감소를검사한다. 성공은학습core수정의수치검증이며자연품질/관계발견성공이아니다. 실패면수치를보존하고INCONCLUSIVE_CERTIFICATE또는IMPLEMENTATION_MISMATCH로종료한다.

CPU1회30초/256MiB,fit2/각200iteration,최대8000backtrack합(fit당),최적화모델2개고정,artifact8MiB/log2MiB. 코드/부모/기존데이터준비/학습corehash동결. 자동재시도0,외부pretrained/새말뭉치0. 준비·보고·전력미측정.

①100%(4/4),②83%(5/6),③~⑥0%·대기. 자연driver/부모문서분리/최강고정대조는이번에실행하지않는다.
