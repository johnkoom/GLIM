# B94 — 현재 TRAIN의 관측된 가변 지원과 지원조건·순위 분리

LM 장점/경로: canonical template를 공유하고 donor값으로 실제 후속을 바꾸는 지원이 있으면 새조합 예측의 증거 후보가 된다. 이번은 그 관측기회 유무를 분리하는 TRAIN 진단이다. `B91 TRAIN → 동일 원문발견 문법의 지원장부 → 같은template의 다양한 donor/target → 원래 eligible조건/빈도shortlist 분리 → 이후관계학습 설계`. 관측지원은 학습가능성·의미·인과기여·새문서전이 성공이 아니다.

## 입력/불변/자원

- 기존 B91 TRAIN26문서/10382records만 읽는다. 고정 FIELD1568+SPLICE504/과거8source/FIRST·LAST/길이조건/비복사 양성 범위, 원래 support·eligible·빈도순위·프로그램·MODEL·closure 불변. EVAL내용/예측/cache·보호자료/newcorpus/GPU/teacher/유료/봉인실험 읽기·실행0, fit0, 품질평가0.
- B91 DISCOVERY/PROGRAMS/TRAIN_FREEZE/TRAIN_RECORDS 및 코드/본계약 hash를 실행 전에 LOCK. B91 closure **metadata**는 읽되 EVAL hash 재검증을 위해 EVAL 데이터를 열지 않는다. LOCK에 실제 사용할 TRAIN 입력과 코드만 들어간다.
- 원래 discover AST에 관측 사건 capture와 반환 book만 더한다. eligibility/발견루프/선택을 바꾸지 않았음을 AST 원복 동치로 검사한다. 독립 감사는 별도 문자열 전수 생성/조립으로 모든 raw 지원을 재구성한다. 현재 입력의397raw/42eligible/24선택·기존지원 내용을 재현하고 그장부를 읽기진단한다. 모델 재선택/학습/같은EVAL 재평가가 아니다.
- CPU numericlibrarythread1(NumPy 전 설정/실제확인), WATCH누적30초/256MiB, main≤20초/audit≤10초 및 남은누적예산, 실패포함. 결과/장부/부분감사 산출물은 assertion 전checkpoint. 입력·구현오류 수리는 같은계약/남은한도에서만 원본보존. cap도달시중지.

## 관측 가변 지원의 정확한 정의

- 모든 positive 사건을 descriptor·template·donor·actualtarget·copied값·actualchange·(doc,pos)로 저장한다. 여러descriptor/mask/FIRST·LAST가 같은사건을설명하므로 program관측수와 unique원문사건·문서수를 구분한다.
- `(descriptor,template전체값)` 고정에서 target≥2/donor≥2/copied값≥2인 그룹을 먼저 찾고 native와 독립Unicode로 모든출력이 actualtarget와 같음을 확인한다.
- FIELD는 고정template의 출력 위치와 복사mask 좌표에서 target field값을 비교한다. SPLICE는 고정template에서 이어지는 donor span의 **출력절대위치**와 세field값을 비교한다. 두event의 output값이 달라지고 최소한 한event에서 template의 같은위치값과 다르면 실제가변좌표다. baseline과같은값을 한event에서 유지한 경우도0변경값으로 숨기지 않는다. SPLICE의최소diff구간상대좌표를 서로 다른 출력의 공통좌표로 오인하지 않는다.
- 기존 B91 eligible의 actual_changes 정의/문턱은 그대로 유지한다. 위절대좌표 진단은 기존지원조건을 완화하거나원래모델을바꾸는것이아니다. template full소거(FIELD7+한glyph) vs 형식보존도분리하되 형식보존을두source인과증명으로부르지않는다.

## 필수 분리와 판정

- raw관측/eligible/선택을 집계하고 variable그룹은 `RAW_ONLY_SUPPORT_REJECTED` / `ELIGIBLE_SHORTLIST_OMITTED` / `SELECTED`로 나눈다. raw에만 있으면 빈도순위가버렸다는결론을내리지않는다. 원래조건미달 사유도기록한다.
- 실제 가변그룹이 하나라도 있으면 TRAIN_VARIABLE_SUPPORT_FOUND, 없으면 NO_OBSERVED_VARIABLE_SUPPORT_IN_SCOPE. raw/eligible/선택 각각의 uniqueevent/doc와 형식보존/소거를 함께보고한다. 작은양성은단계②통과가아니다.
- 진단영역은 비복사한글 target와 지정문법/거리의 양성 발견에한정된다. 그범위관측없음을 언어관계/모든원문/다른역할공유/GLIM가능성 없음으로 확대하지않는다. 같은template반복은 모든관계학습의 수학적 필요조건이아니다.
- 같은template를 고정해도 자연문맥과donor가함께바뀌므로 donor의인과효과는미확인이다. 이후실험은결과에따라새TRAIN 계약으로설계하고, 이번지원으로같은B93 EVAL에재선택·재학습·재평가하지않는다.

①100%,②83%(5/6)체크리스트·③~⑥0대기·목표0%·원래goal활성.
