# B-3 FIT-only 관계 이력 정보 검출 계약

2026-09-29. 활성 목표의 첫 다음 질문: B-2에서 실패한 `관계 호출/관계군 선택`에 **원문에서 이미 관측한 관계의 이력**이 새 정보를 주는가? 이는 새 알고리즘의 사전 입력 검사이며 EVAL 17문서와 GPU는 열지 않는다. 51 FIT 문서만 문서 단위 leave-one-document-out(LODO)로 사용한다.

## LM 장점과 기존 계열과의 경계

목표 이득: 여러 단어에서 관측한 관계를 현재 단어와 연결해, 접미사 암기 없이 필요한 관계 분포를 고르는 것. GLIM 비트의 역할은 이후 관계 주소의 가역 분해·공유·합법 출력/총비용 개선으로 따로 검사한다. 이번 B-3는 그 전제인 **causal 관계 이력의 예측 정보량**만 잰다. 형태 비트만 의미 제어신호로 가정했던 봉인 GAST의 PUSH/POP/스택을 재실행하지 않는다. 이전 suffix/cache의 과거 글자열→다음 글자 표도 만들지 않는다. 다만 이 4-bit 관계 이력은 generic 상태이며 양성이 나도 GLIM 전용 발명으로 세지 않는다.

## 고정 사건·상태

- 입력: 이전 B-2의 FIT 원문·FIT 채택 어절·`FIT_EVENTS.json` 3,060건과 B-1에서 FIT만으로 잠근 4관계군. B-2 사건의 `STOP/REL/OTHER` 및 8개 suffix 라벨을 그대로 쓴다. 관계 suffix 사건은 405건이다. 평가 문서나 TEST 결과를 읽지 않는다.
- 원문 문단을 순서대로 읽고, 현재 어절 **전에** 문장 상태를 읽는다. 새 문단 또는 두 채택 어절 사이의 `.?!`에서 리셋한다. 완료된 직전까지의 어절 중 마지막 한 글자가 8개 접미사형이면 그 소속 관계군을 4-bit `seen_mask`에 켜고 `last_family`를 갱신한다. 이 표면 탐지는 형태소 정답이 아니며 `국가`처럼 우연히 끝나는 단어도 포함한다. 현재 어절은 해당 어절의 모든 접두부 사건을 채점한 **뒤에만** 쓴다.
- 추가 문맥: 현재 문장 안의 이전 채택 어절 수 `0/1-2/3+`, B-2의 직전 어절 끝글자 2-bit 조건. 음성 대조는 문서 안에서 이력 마스크를 고정 seed `20260929`로 사건별 섞어 문서별 마스크 주변분포만 보존한다. 섞은 feature는 실제 causal 모델 후보가 아니라 연결을 깨는 null이다.

## 고정 비교·학습

51-fold LODO에서 매 fold의 50문서만 카운트하여 남은 문서 사건에 확률을 준다. 전체 prior는 범주마다 Laplace(1), 조건표는 강도8의 parent 분포로 수축한다. 분포는 모든 범주에서 양수·정규화되어야 한다. fold별 일치 어절·사건과 현재 어절 후처리 순서를 감사한다.

- 관계군 4분류(REL 405사건 조건부 부품): `GLOBAL`, B-2의 `PREV_2BIT`, `POSITION`, `MASK`, `LAST`, `MASK_POSITION`, `PERMUTED_MASK`.
- 호출 3분류(3,060사건): B-2의 `GATE`, `GATE_POSITION`, `GATE_MASK`, `GATE_LAST`, `GATE_PERMUTED_MASK`. `GATE`는 `(S길이2/3/4+, 앞선 S출현1/2+, S마지막 종성)`이다. child 조건표는 fold 내 같은 `GATE` parent에 강도8로 수축한다.

평균 `−log2 P(정답)`와 문서별 총손실을 보고한다. 호출은 전체/REL/OTHER 손실, 관계군은 REL 손실을 분리한다. 분류 정확도를 보조로 기록하되 사건 불균형에 가려지는지 확인한다. 후속 선택·전체 LM BPC·GLIM58 소유권은 이 검사 범위가 아니다.

## 사전 진입/종료 기준·한도

REL 사건이 서로 다른 FIT 문서≥30곳에 있어야 정보 검사 가능. 관계군 후보 `MASK/LAST/MASK_POSITION` 중 하나가 **최선의** `GLOBAL/PREV_2BIT/POSITION/PERMUTED_MASK`보다 REL 평균 손실≥0.05 bit 개선하고, REL 포함 문서의 과반에서 그 대조보다 손실이 낮아야 다음 잠긴 EVAL 설계 후보가 된다. 호출 후보 `GATE_MASK/GATE_LAST` 중 하나는 **최선의** `GATE/GATE_POSITION/GATE_PERMUTED_MASK`보다 전체 평균≥0.02 bit 개선, REL 평균≥0.05 bit 개선, OTHER 평균 악화≤0.02 bit를 동시에 만족해야 생존한다. 둘 중 하나라도 충족하면 `SCREEN_SIGNAL`, 없으면 이번 상태의 `NO_GAIN_IN_SCOPE`이며 같은 EVAL에서 feature·smoothing 노브를 조정하지 않는다. 원문 순서·확률·fold 불일치는 `IMPLEMENTATION_MISMATCH`; 표본 문서 미달은 `INCONCLUSIVE_SAMPLE`이다.

FIT 51문서·원문≤70,000글자·사건≤5,000건, CPU 자식 누적≤120초/개별≤60초, working/private/commit peak≤256MiB. 독립 감사까지 수행한다. 원본·B-1/B-2 결과·encoder·기본 목표 해시 잠금, GPU/외부 모델 없음. ②는 83%(5/6) 유지하고 ③~⑥은 0%·대기다.
