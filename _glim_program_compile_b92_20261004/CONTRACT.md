# B92 — 동결 가변 프로그램 비용 분리와 exact 실행 컴파일

LM 장점: word별 결과표 없이 공유되는 native 변환을 실제 word 예측에 넣는 비용을 낮출 수 있는가. 경로는 canonical source → 불변 role/field 주소 컴파일 → 가변 donor bit 읽기와 출력주소 조립 → same strong R/Q → 후속 자연 전이·통합·구조비용·Transformer 비교이다. 이번은 실행 가능성 부품이며 단계④나 LM 비용 승리를 선취하지 않는다.

## 범위·불변 사항

- B91 TRAIN26/10382records·프로그램24TRUE+24TOKEN+24SWAP·MODEL·캐시/parent/입력/criteria 불변. B91 종료/90초한도/원본 closure 수정·재학습·EVAL 복구 없음. B92는 별도 비용 질문이지 B91 budget 증설 아님. EVAL/보호자료/newcorpus/GPU/teacher/유료/봉인 해제 없음.
- CPU numeric library thread1, WATCH 누적60초/512MiB(main≤45초, audit≤15초 및 남은시간). attempt 실패 비용도 포함하고 한도 도달시중지. 동일 계약의 구현 오류 수리는 원본/실패비용 보존, 결과로 trace/모델/문턱 바꾸지 않는다.
- TRAIN index를 uniform linspace로256개 선택, target/hit/단어종류로 trace 선택하지 않는다. parent mode는 B91 TRAIN OOF 그대로. 같은 source/context/program/출력 집합을 세 구현에 준다. runtime source eligibility와 donor swap은 문법조건만 쓰며 target는 측정지점 선택에 쓰지 않는다.

## 먼저 profile, 다음 predefined compiler

- 원본 OLD의 고정trace 프로그램 생성과 same parent mass query를 cProfile로 분리. 실행/encoder/decoder/validity/donor 및 scalar/trie/terminal 함수 self·cumulative시간을 저장. 겹치는 cumulative시간을 더하거나 instrumented 시간을 benchmark와 대체하지 않는다. decoder를 원인으로 미리 확정하지 않는다.
- NATIVE_COMPILED: encoder는 canonical 그대로. source native word를 한번 준비, role/position/combined field mask를 사전 컴파일. FIELD는 실제 교체 glyph만 bit-mask/OR하고 legal inverse glyph map으로 읽고 unchanged source word 주소를 그대로 잇는다. glyph map은11172symbol을 직접 canonical encode해 build. build 시간·메모리·cold input encode를 비용에 포함. SPLICE는 native span concat과 같은 source 주소 substring concat을 유지. 주소문자열 재사용은 vector embedding이 아니며 native 필드 실행은 남는다.
- JAMO_COMPILED: 동일 문법/역할/조건/중복제거, source를 Unicode Hangul 인덱스로 준비해 세 자모값 산술로 동일 field 조립. 원 char 입력도 동일한 정보를 가진다. 별도 learned embedding·teacher 없음. FULL field도 partial field와 같은 합법 output을 만든다.
- 두 compiled 구현에 같은 per-record eligibility 준비/동일 expression 중복실행 공유를 적용한다. OLD baseline은 원본 그대로. OLD→compiled 양성은 generic compiler 효과일 수 있으므로 canonical 고유성으로 세지 않는다. ownership 비용 질문은 NATIVE↔JAMO의 별도 동등정보 비교가 필요하다.

## 시간·메모리·동치

- cold trace(source 준비+생성) 5회, OLD/NATIVE/JAMO 순서를 순환. OLD native word cache는 각 trial 시작에 clear. compiled word cache도 매 trial 새로 만든다. glyph/program index build는 각 compiler의 일회 cold 총비용에 별도 더한다. 매 word/glyph encode·index·eligibility·donor·주소생성/temp 포함. warmed prepared-source 생성도 같은 순서5회 측정하되 cold 비용 대신 주장하지 않는다.
- parent query+selectedRmass+actual frozen Q target read는 각 구현 같은trace/parent/θ,5회측정한다. source generation의 cold 비용과 parent+Q 시간을 같이 더한 trace pipeline 결과도 보고한다. 원문chunk 처리/API trace 시간이며 전체 LM train/inference 시간·전력·GPU·Transformer 비교가 아니다.
- 동일프로세스 sequential 비교이므로 wall-time median/min/max 및 순서 모두 공개. 독립process confidence interval 또는 강한 runtime 일반화는 없음. engine/wrapper/WATCH peak 외에 indices/compiled program/source cache reachable Python bytes와 논리 glyph payload 크기 회계. 공통 parent/records/caches도 파일 크기로 따로 공개.
- 모든 TRAIN814882feature incidence와10382rows의 output/activation을 두 compiler가 동결cache와 대조한다. source/target/native encoding·COPY·중복输出·SWAP fallback 보존. feature+output+fixed R/θ 동일이면 Q 동일; sampled same-parent word mass/target Q를 원본cache와 <=1e-10logprob 비교한다. 전체TRAIN parent query 재실행은 아니라고 밝힌다.
- legal alphabet11172개 encode/decode/inverse 일치,각 glyph당 cyclic donor(g+389)%11172와7mask(78204조립)의 native/Jamo 일치. disjoint legal field-copy의 대수적 성질로 모든 donor 쌍에 합법임을 설명하되 all-pair 전수검사라고쓰지 않는다. SPLICE선택0이므로 synthetic boundary/length fixture로만 검사하고 natural splice 학습성공이라쓰지 않는다.

## 판정과 다음 단계

- 동치 실패 → IMPLEMENTATION_MISMATCH; budget/time 실패 → INCONCLUSIVE_EXECUTION_BUDGET. 동치/parentQ 검사 통과 → PASS_EXACT_PROGRAM_COMPILER_IN_SCOPE.
- native cold(index build 포함) 및warm generation median이 OLD보다 모두낮고 trace cold total(부모Q 포함)이 OLD보다낮으면 LIMITED_COMPILER_COST_SIGNAL. NATIVE와JAMO의 비용은 별도 실제측정값으로 보고하고 고유승리로자동채택하지 않는다. 어느경우도 stage② 완료/자연 전이/total LM비용/Transformer 승리 아님.
- B91 품질은 여전히미완료. 16template소거/17형식보존 사건의 관계기여도未확인. compiler로 이 문제가 해결됐다고쓰지 않는다. 같은모델의 평가완료는 이번범위에없고 별도 질문/정확identity/누적비용/승인범위를 먼저 제시한다.

현재①100%,②83%(5/6),③~⑥0대기,목표0%,원래goal활성. 비용 부품 PASS를 구성 체크리스트 마지막 관문과 바꾸지 않는다.
