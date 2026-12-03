# 글림 프레임 흐름에서 관측 후 학습 — 2026-09-17

질문: 사전 집계 후 동결하는 대신 한 번의 흐름에서 예측 후 통계와 관계 신뢰도를 갱신하면
후속 예측이 개선되는가? 개선 중 canonical 비트 관계가 더하는 부분이 있는가?
glim-experiment 작은 CPU 부품진단, GLIM_DEFAULT_GOAL.md 유지.
GLIM3_180의 int8순환전이/자격흔적 학습과 GLIM4 recurrent bit lattice는 재실행하지 않는다.
이번 것은 명시적 빈도기억과 온라인 예측 우도 credit이며 새 수학/새 알고리즘 발명으로 주장하지 않는다.
이전 관계선택 계열의 흐름 학습 가능성을 분리하는 진단이다.

TRAIN51문서66,248자 SHA256 76104c285640e6a8c7f8abf9bc3674cb78b1688f4f61acffe6a7cd2ae50cdcd5만 사용.
SHA256(stream-doc-98301|id) 순으로26문서 warmup,25문서 순차평가. 문서 안 문단순서 유지.
이미 연구에 사용한 TRAIN내 개발진단이며 독립 새 TEST가 아니다. CAL/TEST 읽지 않음.
모든 원문글자와 문단EOS 포함. 문단마다 이전두글자 초기화, 학습장부는 문서 사이에도 유지.
평가정답도 해당예측 채점후 학습되며 다음예측에 사용된다. 고정모델 held-out 점수와 혼동하지 않는다.

State: global/직전글자/직전두글자 완성출력 Counter, HH전체출력/4비트분기출력 Counter,
각분기의 BASE 대비 관계후보 누적 log우도비. 몸통의 잠재연속벡터/역전파/embedding 없음.
HH는 이전 두글자 모두 완성한글. TRUE분기=2*older code bit10 + newer code bit15 (기존양성 부품에서 고정).
SHUFFLE는 모든11,172 canonical코드를 SHA256(stream-code-98302|Unicode) 순환치환, 동일4분기용량.
빈도까지 같게 맞춘 대조는 아니다. 분기점유수 보고. 자연 TRUE 고유효과 확정은 별도통제가 필요.

Read: U=1,112,065(Unicode scalar+EOS), p0=(c0+8/U)/(N0+8), p1=(c1+16*p0)/(N1+16),
BASE=(c2+64*p1)/(N2+64). HH전체 prior H=(cHH+32*p0)/(NHH+32),
분기 R=(cBranch+32*H)/(NBranch+32), 후보 Q=(c2+64*(.75*p1+.25*R))/(N2+64).
HH에서 w=logistic(logodds), TRUE=(1-w)*BASE+w*Q. 비HH는 BASE.
각분기 logodds초기0, 관측후 logodds += log(Q(y)/BASE(y)); 별도감쇠/문턱/학습률조정 없음.
logistic의 부동소수점 포화는 그대로 기록하며 clip으로 재활성화하지 않는다.
모든 출력은 동일 U에 대한 양수 정규화 공동분포이며 EOS/미등록 출력도 포함한다.

Write/Credit: 실제y 도착후만 빈도+1 및 해당분기 우도비 갱신. 모든확률은 쓰기전 상태로 채점.
Compose: 이전 두 완성글자의58비트를 해당비트주소로 조합. 입력은 한글58bit를 순서대로 수신하고
프레임완료 뒤에만 글자로 복원/학습. 비한글은 scalar 그대로. 프레임 중간은 decoder상태만 갱신.
이는 bit당가중치학습이나 끝없이 경계없는원시bit모델이 아니다. 문자복원색인 비용도 보존한다.

비교: BASE_LIVE / BASE_FROZEN / TRUE_LIVE / TRUE_FROZEN / SHUFFLE_LIVE / TRUE_FIXED_CREDIT.
모두 동일26문서 warmup. FROZEN은 빈도와credit동결. TRUE_FIXED_CREDIT는 빈도만 LIVE, credit은warmup고정.
warmup상태를 잠근 뒤25문서를 한 번씩 predict→observe. 평가중스윕/seed변경/재선택 없음.
흐름학습 신호: TRUE_LIVE가TRUE_FROZEN보다>=.01원문BPC 개선.
비트추가 신호: TRUE_LIVE가BASE_LIVE 및 SHUFFLE_LIVE보다각각>=.01개선.
credit추가 신호: TRUE_LIVE가TRUE_FIXED_CREDIT보다>=.005개선.
첫조건만성공하면 온라인갱신 양성일뿐 비트고유성과로 세지 않음. 단계②83%유지.
문서별/평가전후반/EOS/처리시간/상태json크기/peak메모리/credit가중치 보고.
동결대조는 추가학습량이 다르므로 동예산우위 비교가 아니다.

CPU 실행90초256MiB, 독립감사90초256MiB, 오류포함 누적240초 watchdog.
독립 감사는 raw원문Counter/Unicode분해분기/양수분해확률/관측후credit 및 모든예측 대조.
프레임decoder의전코드왕복, prefix변경후앞선예측불변(미래정보차단) 작은검사 포함.
입력/encoder/goal/코드hash 보호. GPU/외부모델/봉인실험 재실행 없음.
