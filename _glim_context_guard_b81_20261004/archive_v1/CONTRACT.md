# B81: 내부 필드 관계에 따른 프로그램·source 호출

LM 장점: 어휘 이름별 표 대신 반복되는 한글 내부 필드 관계로 적절한 이전 어절을 호출해 새 어절 값의 전체 예측 손실을 줄이는가. 경로는 완료 packed58 어절 → 직전 두 raw chunk의 LAST 완전필드 관계 → guard별 프로그램×source 책임량 학습 → 전체 어절/실제 경계/EOS 우도다. 의미 그 자체·신규 발명·물리적 속도 우위를 주장하지 않는다.

같은 B79/B80 TRAIN26/EVAL25 개발 문서, source8, 189프로그램/81SINGLE, COUNT_ROUTE, BASE/COPY 총질량과 legal wholeword 출력을 유지한다. 과거 B77은 전체 word의 RGS로 source/NONE를 골랐다. 이번 것은 q1/q2 내부필드 관계로 programme/source 분포를 바꾼다. B79 matching에 이미 포함된 정보의 함수일 수 있으므로 새 정보 추가라고 하지 않는다. 봉인 suffix/cache/AREM/HCTW/DCL/ELCC의 재실행이 아니다.

State/Write/Compose/LegalOutput은 B79의 완료 raw chunk 순서·pure-Han source8·원래 packed frame·문서 reset·wholeword 혼합 계약을 인용한다. 변경 Read는 정답 이전 마지막 두 raw chunk가 모두 pure-Han이면 각각 LAST glyph의 완전 CHO/JUNG/JONG XOR/mask 같음을 1/2/4에 놓은 guard0..7, 아니면 NULL8이다. raw empty/비한글을 건너뛰지 않는다. Credit는 guard별 π_ROOT/π_programme,source의 정규화 전체 어절 log likelihood다. 정답을 쓸 수 있는 것은 TRAIN 책임량 갱신이며 예측 guard에는 정답을 쓰지 않는다.

## 고정 후보와 대조

TRUE/SHUFFLE/JAMO는 같은 codebook의 guard와 matching. TIME_ONLY/GLYPH/SINGLE_FIELD에는 TRUE guard를 주어 같은 분할 정보를 허용한다. TRUE_SHUF_GUARD는 TRUE matching과 SHUFFLE guard만 결합한다. GUARD_REMOVED9는 TRUE matching에서 모든 guard의 π를 같게 묶어 pooled prior총9로 적합한다. B80의 GLOBAL_TRUE(prior1)는 변경 없이 기존 점수를 기준으로 쓴다. TRUE_SWAP은 TRUE의 guard·π와 기존 eligible 내 역순 matching을 쓴다. 새 seed/guard/문턱 탐색은 없다.

각 조건부 셀 prior총1=.5ROOT/.5나머지 균등이다. 9셀 전체총9와 GUARD_REMOVED9의 total9를 맞춰 정규화 강화만의 효과를 분리한다. 조건부 모델7종×9셀+pooled1=64 fit. 용량 동일 대조는 TIME/GLYPH/SHUFFLE/TRUE_SHUF_GUARD이며 SINGLE은 작은 용량 보조다. JAMO는 같은 정보/계산 결과 대조이며 품질 승리 대상이 아니다. 독립 학습된 자모 발명으로 부르지 않는다.

## 학습 정확도·자원·freeze

B80 Woodbury Newton/정확 TRAIN 중복열 prior분배를 재사용하고 오차 tolerance만 함수 인자로 만든다. 각 조건부 셀 gap≤0.01/9 nat, 따라서 전체 정규화 TRAIN 목적 오차 상계 합≤0.01nat. pooled 모델은 gap≤0.01nat. copy-positive0셀은 prior가 정확한 최적해인 fallback으로 고정하고 그 셀의 예측 이득을 학습된 호출의 증거로 분리하지 않는다. warmstart는 해당 B80 모델. 셀당 최대100 accepted update, 모든 시도 누적1000. 정확도 미달이면 INCONCLUSIVE_OPTIMIZATION, EVAL 의미 내용 파싱 전에 종료한다. TRUE/JAMO 동일성 assertion은 성공 경로에만 둔다.

CPU child 누적120초/512MiB/thread1: smoke5/main50/audit55/오류잔여10. 제한이 회차보다 우선이다. 실패 source/LOCK/log 보존 후 같은 범위 잔여 한도에서만 수정한다. 원래 B79/B80 데이터·모델·결과 불변. 새 corpus/보호 CAL/TEST/HOLDOUT/GPU/외부 teacher/봉인 재실행 없음.

MODEL/guard/prior/TRACE/certificates를 TRAIN_FREEZE 후 같은 노출 development EVAL을 단회 평가한다. 이미 노출된 자료여서 독립 일반화 확정은 아니다. EVAL로 guard/iteration/tolerance/seed/prior를 조정하지 않는다. 한글/공백/비한글/미등록 값/EOS 전40088기호 채점, 음성 COPY 사건의 모델 차이0, BASE/COPY 질량 보존.

## 사전 판정

TRUE 전체 및 관측전 unseen-pool층이 COUNT_ROUTE/GLOBAL_TRUE/GUARD_REMOVED9/TIME_ONLY/GLYPH/SINGLE_FIELD/SHUFFLE/TRUE_SHUF_GUARD/TRUE_SWAP 전부보다 낮은 손실, 문서bootstrap2000 seed7901 TRUE−COUNT 및 매 재표집 최강 비TRUE 대조95%하한>0, 실제 TRAIN밖 copy word>=20종/8문서가 모두 필요하다. 통과 LIMITED_CONTEXT_GUARD_SIGNAL, 품질 미달 NO_GAIN_IN_CONTEXT_GUARD_SCOPE, 표본미달 INCONCLUSIVE_SAMPLE. 학습0셀/학습된셀의 EVAL 기여를 분리한다.

독립 감사는 raw Unicode 초/중/종 분해로 guard 전수 대조, 원래 전체 expert gradient로 gap 합계, prior분배/trace/update/모든전체점수/질량/CI/관문을 검산한다. raw parser/native matching/codec의 변경 없는 B79/B80 감사는 hash 재사용한다. 후보가 양성이어도 GLIM소유권/총비용/단계②완료/Transformer승리로 승격하지 않는다. ①100%,②83%(5/6),③~⑥0대기,목표0%,원래 goal 활성.
