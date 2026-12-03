# B82: 고정 wholeword COPY 출력의 선택 상한

LM 인과 질문: canonical 내부필드 관계로 과거 어절을 부르는 현재 출력 경로가 완벽한 선택을 해도 전체 원문 손실을 얼마나 줄일 수 있는가. 반복 실패에서 학습기와 출력 가능 공간을 분리해 다음 알고리즘의 개발 범위를 결정한다. B69의 문자 pair 보정 상한과 다른, B79–81의 고정 wholeword expert 언어 진단이다.

입력은 이미 노출된 TRAIN26/EVAL25의 B77 records/L/COUNT, B79 matching/read/codebook와 B80/B81 frozen prediction/audit뿐이다. 새 학습·원본 모델 변경·조건 확장·새corpus·GPU·보호 CAL/TEST/HOLDOUT·외부 teacher·봉인 재실행 없음. EVAL 정답은 이 상한의 사후 진단에 쓰며 향후 같은 시험의 독립 성공 주장으로 재사용하지 않는다.

State/Read/LegalOutput은 B79를 인용한다. b=COUNT BASE질량,c=COUNT 유효 COPY 총질량 고정. ROOT expert는COUNT; 결속(r,j) expert는 b*BASE+c*COPY_j, 불결속은ROOT다. 고정 chunk 직전 문맥에서 어떤 π를 택해도 Q(y)=Σπ_e P_e(y)≤max_e P_e(y). chunk별ROOT/허용source 최대점확률을 쓰면 전체 log-loss의 낙관 하한·개선 상한을 얻는다. target-aware maximum은 일반적으로 전체 출력공간에서 정규화되지 않으므로 합법모델·실제BPC·학습 이득으로 부르지 않는다. 어절 중간에 새 action을 생성하는 다른 언어, COPY/BASE질량 변경, 다른부모, 더넓은source/합성출력에는 적용하지 않는다. B77/B78 전체는 포함하지 않는다.

TRUE/TIME_ONLY/GLYPH/SINGLE_FIELD/SHUFFLE/JAMO/TRUE_SWAP frozen matching의 상한과, 같은 b,c로 모든valid source8을 허용한 FREE_POOL 별도 상한을 계산한다. programmes의 union으로source접근을 줄여 계산하고, 독립감사는 원래1513/649 expert corner를 직접 순회해 같은 max인지 확인한다. 규칙별gain이나중복word gain을더하지 않는다. 동일word여러source도같은점확률의후보일뿐최대한번이다.

사전 확인: 모든각모델은해당언어max 이하, FREE_POOL≥각고정언어, TRUE=SINGLE maximum(복합mask일치가단일mask일치를함의해출력corner집합동일), JAMO=TRUE, source0는strict source<reader 때문에항상접근불가. 가장최근pure-Han source뒤에유효pure-Han reader는없고empty/비한글은readerframe이없다. nearest-hit/nearest-only/older-hit와word전체접근을분리해이명제를검산한다. 복합field가학습선택에무용하다는뜻은아니다.

TRUE의정답접근분해는배타적순서로한다: sourcepool에정답없음 → 유효reader없음 → 유효reader는있지만시간제약충족정답source없음 → eligible정답source는있지만필드일치없음 → 접근가능. 각word의모든과거occurrence를고려한다. TRAIN/EVAL·전체/unseenpool·문서·nearest층·비복사어절을분리한다. frozen COUNT와현재model 손실은진단기준이지Transformer결과가아니다.

CPU child누적45초/512MiB/thread1: smoke5/main15/audit20/오류잔여5. 실패source/LOCK/log보존. hash 잠금뒤실행하며원본은불변. 수치·수학scope·source분해·원래corner전수·현재모델bound·전체40088기호/44734 TRAIN기호를검산하면 OUTPUT_SCOPE_CEILING_VERIFIED. 상한크기로학습성공·GLIM폐기·최종목표달성을판정하지않고결과후효과문턱을만들지않는다. 입력/검산문제는별도판정한다.

①100%,②83%(5/6)구성체크리스트,③~⑥0대기,목표0%,원래goal활성. 이번성과는출력가능공간과접근제약의검증이며품질단계달성률이아니다.
