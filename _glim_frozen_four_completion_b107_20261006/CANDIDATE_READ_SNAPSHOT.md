# B107 — 네 모델을 동결하고 남은 섞은관계 대조를 완결한다

상태: 실행 전 설계. B106 main은 시간상한 종료를 보존하며 재개하지 않는다.

## LM 장점과 판별 질문
부품별 관계의 선택오차 공유가 강한 FIXED·전역연산·섞은관계보다 실제 원문 예측을 개선하는가. 단계②의 품질 질문이다. B106은 네 모델이 독립 전체 FIT 인증됐고 마지막 SHUFFLE만 미완료였으므로, 네 모델을 다시 학습하지 않고 아직 결과를 보지 않은 동일 비교를 완결한다. 새 모델/학습관문/λ/seed/공유입도를 추가하거나 바꾸지 않는다.

## 불변과 유일한 남은 학습
B106 GLOBAL/FIELD/ADDITIVE/JOINT 네 완성모델, FIT 예측, 원시 dense 미분 인증·exact kernel 감사·계약·입력·코드를 불변 closure로 계승한다. 원본 네 모델 JSON을 byte snapshot하고 네 개별 레코드 hash 및 파라미터를 검산한다. 전체 MODEL의 파일 hash는 다섯 번째 모델 추가로 달라지므로 이전 전체 파일과 같은 byte라고 주장하지 않는다. B106 FIT 네 모델 예측은 값 그대로 복사하며 이를 독립 감사에서 확인한다.

FIELD_SHUFFLE 하나만 동일 FIT13/4718행에서 새 초기0로 학습한다. B106 checkpoint는 입력·warmstart로 사용하지 않는다. 실제 shuffled feature, 같은 fast exact objective, λ1 fixed-valid 전행분산 prior, 같은 L-BFGS-B gtol.001/ftol2.22e-16/maxiter10000/maxfun30000이다. optimizer success와 rawgradient∞≤.001 둘 다 필요하다. 원래 후보/COPY/GEN/fallback·NULL·valid 경쟁분모·전4718행 prior를 유지한다. 역할/공유단위는 제공되고 점수만 학습된다.

이 절차는 B106 cap 재개가 아니라 불변 네 모델을 재사용하는 별도 completion contract다. 전5모델을 다시 학습하거나 cap가 끝난 optimizer를 이어서 성공으로 바꾸지 않는다. 동결 네 모델 원래 학습·검산 비용을 총계보에 포함한다.

## 채점과 검산
다섯 모델이 인증된 뒤에만 기존 노출 TRAIN DIAG13/5664행24040기호를 단회 채점한다. original grouped objective를 사용한다. primary FIELD vs FIXED/GLOBAL/SHUFFLE 각각 전체≥1bit 및 문서bootstrap1000/seed10001 95%하한>0, 생성비복사≥20행/≥5문서. ADD/JOINT도 전부 공개하고 이를 못넘으면 최적입도라고 하지 않는다. 미완료면 DIAG품질 미판정이다. 이미 노출된 개발자료이므로 새문서 일반화나 Transformer 성공으로 확대하지 않는다.

독립 감사는 네 모델 byte snapshot/개별hash/FIT예측값 및 부모 전체FIT 인증을 계승하고, 새 SHUFFLE의 전체 FIT dense 우도·미분·prior·FD·zero/126상태 projection·실제 shuffled compile 최종값 old/new 계산·공통score이동을 새로 검산한다. 네 부모 인증은 재실행한 척하지 않고 inherited로 기록한다. 모든 여섯 분포의 DIAG 전체 원문 logprob·정규화·질량·문서합·층별손실·bootstrap·관문·동결hash는 새로 독립 재계산한다. 품질채점모델이 부모와다르거나 source가변경되면 중단한다.

## 한도와 종료
CPU thread1/main30초+audit30초/누적60초/512MiB. 모든 child import/hash/컴파일/prepare/학습/예측/파일/감사/실패를 계측하고 parent B99~106 비용을 별도로 합산한다. 코드·보고서 작성은 별도다. B105/B106 시간 실패를 지우지 않는다. 새corpus/GPU/보호CAL·TEST·HOLDOUT/B93 EVAL/외부모델·교사·유료/봉인해제0. 결과 뒤 동일DIAG에 λ/입도/seed/관문을 맞추지 않는다.

①100%(4/4),②83%(5/6),③~⑥0%대기·최종목표0%활성. 현재 품질질문을 끝내고 실제 결과가 다음 알고리즘 선택을 바꾸게 한다.
