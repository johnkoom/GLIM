# B117 조건부 출력 연결별 관측 후 신뢰

전체 GOAL 계속 요청의 작은 CPU 개발 진단이다. B116은 새 문서 동결 점수와 전수 감사를 완료해 다음 행동을 바꾼 progress다. B116의 16문서를 읽거나 수리하지 않는다. 최종 목표는 동일 조건 Transformer 초과이며 이 부품으로 대체하지 않는다.

LM 장점과 경로: 현재 글자의 canonical 종성 부분주소로 후속 공동 관측을 공유하고, 출력 초성/중성/종성 연결마다 실제 과거 오차로 그 공유의 사용량을 학습한다. 비트 구조 공유 → 조건부 관계의 신뢰 → 전체 개발 예측 → 새 독립 문서 및 구조/총비용 검증 → 통합/확대 → Transformer 비교다. 과거의 전체 글자 사용량 하나가 맞지 않는 문제를 출력 연결 단위로 나누는 가설이다. 성공을 보장하지 않는다.

## 계보와 고정 부품

관측 후 순차 우도 경쟁은 2026-09-09 방식 경쟁에 이미 있다. B58은 인과적으로 자라는 FIT 부모로 고정 필드 치환 계수를 학습하고 동결 SELECT에 적용했다. 9월 17~19일은 완성 글자 장부와 고정 입력 비트 분기 bank를 갱신/선택했다. 이번에는 B114의 이미 동결된 R와 C→V|C→T|C,V 전체 합법 공동분포를 사용하며, 완성 글자 조회 방식 하나가 아니라 출력 조건부 각 노드의 두 전문가 우도를 별도로 학습한다. 새 수학/세계 최초/GLIM 독점 주장은 없다. 기존 HCTW/DCL V2/ELCC/suffix/cache/AREM/BCTM 또는 봉인 bank의 재실행과 노브 변경은 없다.

입력은 B71 TRAIN_ROWS의 A13 20694기호와 노출 개발 B13 24040기호, B114 MODEL/PARENT/CODEC/PERMUTATION 및 encoder/B111/B114 core다. R/공유 histogram/TAU64/필드 순서/active/seed11401 모두 B114 그대로 동결한다. base fit 0회. A는 독립 감사에서 기존 빈도 복구만 한다. B는 기존 반복 노출 개발자료이므로 새 독립 평가가 아니다. B116 본문/확률/점수 읽기 0, 보호 EVAL/CALTEST/HOLDOUT/GPU/pretrained/teacher/유료/새 corpus 0.

## 실제 여섯 계약과 인과 순서

State: B114 과거 문자 2개, 현재 prefix, 직전 완료 2어절과 동결 장부; 문서 내 새 희소 신뢰장부. 문서마다 history와 신뢰 초기화. 신뢰는 문서 간 전달하지 않는다.

Read: active는 현재 prefix 비어있지 않음 및 이미 관측한 마지막 글자 Han. R의 같은 관측 전 history에서 r=R_y, h=R_Han, a=R_C, b=R_CV. Han 조건 전문가 r_C=a/h, r_V=b/a, r_T=r/b. 공유 전문가 s_C=(n_C+64*r_C)/(N+64), s_V=(n_CV+64*r_V)/(n_C+64), s_T=(n_y+64*r_T)/(n_CV+64). 비어있는 histogram은 세 전문가 모두 R 조건분포.

신뢰 노드 key는 (source_context, field_stage, output_prefix)다. C는 빈 출력 prefix, V는 C, T는 (C,V). TRUE source_context는 이미 관측된 글자의 canonical58 종성 mask. 출력 prefix는 합법 공동분포의 조건부 분해 인수이며 정답을 보고 사용량을 미리 맞추는 입력 feature가 아니다. 모든 가능한 출력 경로의 신뢰는 현재 글자 관측 전에 고정된다. C/V/T 단계 사이에 Credit/history 갱신을 하지 않는다.

Credit: 각 노드 두 전문가 누적 자연로그 우도 L_R,L_S는 0에서 시작. g=exp(L_S)/(exp(L_R)+exp(L_S)), 안정적 logistic 계산. Read 조건분포 q_f=(1-g)r_f+g*s_f. 실제 전체 글자 예측을 채점한 뒤, active Han 실제 경로의 세 노드에 각 전문가 log 우도를 한 번 더한다. 비한글/경계/EOS는 신뢰 갱신 0. 임의 step size, support bin, decay, warm 학습, g 튜닝 없다. 다음 글자부터 갱신 효과가 나타난다.

Write: 기존 R와 shared histogram은 변경하지 않는다. 신뢰장부만 관측 후 쓰고 history를 관측 후 전진한다. Compose: 고정 빈도 집계와 신뢰 로그 증거의 합산은 가능하지만 상태 이력/예측 결과의 임의 구간 exact 합성을 주장하지 않는다.

LegalOutput: Q_y=h*q_C*q_V*q_T for active Han, 나머지는 R_y. 각 조건분포가 양수/정규화하므로 11172 전체 합법 Han 출력은 h를 보존하고 Unicode scalar+EOS 전체 확률도 보존한다. 미등록 C/CV는 R 조건으로 복귀. EOS의 R 양수 하한 유지.

## 사전 고정 대조와 문턱

10 arms: R; FIXED_JOINT=.5R+.5S_TRUE; FIXED_FIELD=각 조건 노드 .5 동결; JOINT_TRUE=종성 context별 완성 글자 R/S 순차 우도 경쟁; NODE_GLOBAL=공유 전문가 TRUE를 쓰되 신뢰 key에서 source_context만 제거; NODE_TRUE; NODE_STATIC=입력 context 0; NODE_TOKEN=입력 exact codeword; NODE_SHUF=seed11401 가역 glyph 순열 후 종성; NODE_JAMO=별도 B114 JAMO count와 종성 index. NODE_GLOBAL도 field/output prefix별 신뢰가 있어 전역 scalar가 아니다. 모든 학습 arm 문서 초기 신뢰 .5, 같은 원문/순서/피드백/출력 구조. FIXED는 신뢰 추가 학습량 0인 사용량 학습 대조다.

NODE_TRUE가 R/FIXED_JOINT/FIXED_FIELD/JOINT_TRUE/NODE_GLOBAL/NODE_STATIC/NODE_TOKEN/NODE_SHUF 각각 전체 BPC .002 이상 개선하고, 13문서 재표집 2000회 seed11702에서 매회 최강 대조 대비 bit 이득 95% 구간 하한 >0이면 개발 primary PASS. 하나라도 미달이면 NO_GAIN_IN_SCOPE. JAMO 동치면 native58 고유 품질 이점 없음. TOKEN은 더 큰 입력 context 용량, SHUF는 빈도 점유 불일치 가능; 문턱 통과해도 완전 용량 일치 인과/독립 이전/총비용 이점/②완료 아님. 실패 후 노브/seed/문서/문턱 수리 없음.

## 수학 및 감사

고정 노드 j에서 인과 혼합 누적 손실은 -log2((prod r_j+prod s_j)/2). 따라서 해당 노드 최선 두 전문가보다 최대 1bit 추가, 모든 방문 노드 합 상한은 방문 노드 수 bit다. 이 보장은 사후 노드별 최선 비교에 관한 것이며 최소 BPC, 다른 알고리즘 승리, 신뢰 일반화 보장이 아니다. 출력 경로가 실제 관측 후 선택돼도 각 가능한 경로의 predictor는 관측 전에 정의된다. 문서 초기화 비용은 문서마다 다시 발생한다. 방문 노드가 많으면 이 보장이 느슨하다.

별도 Unicode/Counter 구현으로 A 부모와 모든 공유 histogram을 복구하고 24040기호의 관측 전 확률, 신뢰, 최종 문서별 증거장부/점수/CI/판정을 재계산한다. 노드 혼합 누적 손실과 일괄 우도식을 모든 방문 노드에서 검산. 사전 고정 첫 개발 문서 pos>=32와>=128의 첫 active Han 두 관측 전 상태에서 10arm ×11172음절 전분포/양수/Han질량 및 비한글/EOS 불변, Read 무변경 검사. JAMO 동치/11172 encoder 왕복/무관측 fallback도 검사한다. 주 agent가 별도 수치 구현 작성, 기존 단일 읽기 전용 redteam은 계약·코드·판정을 검토한다.

CPU1thread run30s+audit30s 누적60s, peak working/private/commit256MiB, JSON 각64MiB, 산출물 전체64MiB. WATCH 모든 실패 비용 포함. 상한 도달 시 같은 main 재시작/증액/부분 이어학습 없음. 구현 오류는 기록 후 남은 원예산 내 수리 가능, 결과 확인 뒤 알고리즘 수리 불가. 개발 채점 단회. 준비/compile/읽기 검토/보고 벽시계는 별도이며 전체 LM 속도/전력 우위 측정 아님. 장부 항목/직렬화 bytes/프로세스 peak 보고, native bitwise 처리량 주장은 없음.

①100%(4/4),②83%(5/6),③~⑥0%대기, 최종0%·전체 GOAL 활성.
