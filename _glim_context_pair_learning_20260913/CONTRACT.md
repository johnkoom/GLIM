# 문맥쌍 출력 치환의 작은 학습 진단

2026-09-13. 사용자 ㄱ ㄱ: 직전 제안한 중복 제외 후 출력 변화 학습/단순 복사 비교 실행.
기존 가설/coverage를 따른다. 자연 LM 전체 실험이나 과거 봉인 XOR 모델 재실행이 아니다.
glim-experiment 현재 운영 적용. 입력 기존 재현 TRAIN66,248자와 잠긴 coverage 선택929쌍.
CAL/TEST 미열람. 재사용 TRAIN 안의 문맥 일반화 진단이며 독립 문서/최종 성능이 아니다.

데이터와 누출 통제:
1. 선택929쌍의 fold0/1 양쪽에 등장하는232문맥을 모두 제거. 해당 문맥이 끝점인 쌍도 모두 제거.
2. 남은 서명에서 fit(fold0)2쌍 이상/eval(fold1)2쌍 이상만 유지. seed/최소빈도 재탐색 없음.
3. 방향은 canonical 작은 입력 필드값 문맥=donor, 큰 값 문맥=target으로 고정.
4. fit 모든 끝점과 eval 모든 끝점의 교집합0. 입력 지지량을 보고 고른 선택임을 공개.
5. prepare만 원문을 읽어 FIT와 EVAL_DONORS/EVAL_TARGETS 파일로 분리. run은 MODEL_LOCK을
   쓴 뒤 EVAL_TARGETS를 처음 읽는다. fit 예측용 전역 빈도에는 fit 고유 문맥의 출력만 포함.
6. 평가 donor와 target이 같은 eval fold에서 역할을 달리하며 겹칠 수 있으므로 공개한다.
   donor의 관측 분포가 주어진 쌍 관계 검사이고, causal online LM으로 해석하지 않는다.

확률: 전체 Unicode scalar+EOS(0x110000), surrogate 제외, U=1,112,065.
P0=(fit 고유 문맥 출력 합계 + 8/U)/(전체 fit 출력수+8).
donor R=(donor 출력count+32*P0)/(donor count합+32).
각 역할에서 두 canonical 필드값을 맞바꾸는 최대3교환의 곱 T(길이필드 포함).
비한글/EOS 항등. P_T(y)=R(T(y)). T는 자기 역함수인 순열로 합법성과 전체 질량을 보존.
같은 T의 Unicode 역할 정수 구현은 실행 검산이며 독립 학습 대조가 아니다.

학습 고정:
- fit 각 쌍의 donor/target 한글 출력 상위4개씩(빈도 내림차순, 코드포인트 오름차순).
- 16조합으로 역할별 값 교환 T 후보. 후보 지지=sum min(두 출력 빈도), 같은 T 합산.
- 서명마다 지지 내림차순/규칙 사전순 상위64개 + 항등, 총<=65.
- fit의 target 사건 로그손실 합을 최소화하는 T 선택. 1e-9bit 이하 동률은 항등 우선/사전순.
- GLOBAL도 동일한 방법으로 모든 fit쌍에서 후보64개+항등을 만들고 전체 fit 손실 최소화.
- SHUFFLED_RULE은 선택 서명을 고정 SHA256(seed97801+서명)순으로 정렬한 뒤 선택된 규칙을
  한 칸 순환. 규칙 멀티셋 동일, 연결만 제거. GLIM 표현 SHUFFLE 독립학습 대조가 아님.
- 비교4개: IDENTITY, LEARNED, GLOBAL, SHUFFLED_RULE. eta/혼합/재튜닝 없음.

평가: 남은 eval 모든 쌍의 target 출력 사건당 bits. 같은 target이 여러 donor쌍에 등장하면
여러 관계 질문으로 중복될 수 있으며 총관계사건/고유target사건/중복계수를 공개한다.
전체 원문 BPC나 표본 독립 CI로 부르지 않는다. 쌍별/서명별 절약과 기여 집중도도 기록.
사전 문턱: LEARNED가 IDENTITY와 GLOBAL 각각0.01bit/관계사건 이상 개선하고
SHUFFLED_RULE보다 양수이면 LIMITED_SIGNAL_COMPONENT. 그 외 NO_GAIN_IN_SCOPE.
학습/검사 가능한 서명0이면 INPUT_INSUFFICIENT_IN_SCOPE로 중단.
단순 입력 반복/계산 일치를 자연 규칙 효과로 세지 않는다. ②83%,③~⑥0% 유지.

자원: prepare/run/audit 및 오류수정 누적240초, 각256MiB. 기본배분30/90/90초,
나머지30초는 입력/구현 오류 수정에만 사용. 후보/seed 증가 없음. watchdog 강제.
보호 입력·기존가설·기존coverage·encoder·goal 해시 기록/불변 확인.
독립 auditor: 원문 후속 Counter 재집계, Unicode 역할 치환으로 모든 후보 fit loss/선택 및
모든 eval 확률/합을 검산. main 함수 재사용 금지. 선택된 T는 합법음절 전부 순열 검사.
