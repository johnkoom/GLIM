# B40 후보: 문서 밖 부모로 관계 Credit 학습

2026-10-01. 설계만 작성, 미실행. B39의 자기 관측 영향은 원인 후보이며 성능 판정이 아니다.

LM 이점 경로: `ordered GLIM 부분주소 → 여러 단어에 공유하는 조건 → 그 문서를 기억하지 않은 부모의 오차 학습 → 독립 문서 예측에서 유용할 때만 호출`. 현재 ②단계 Credit의 통계 입력을 바꾸며 원래 자연 목표·부모 최종 품질·선택 문턱은 유지한다.

가설: 자기 문서를 포함하지 않은 부모로 얻은 source/Fork 계수가 새 문서의 부모 잔여 오차를 더 잘 예측한다. 동등한 학습 크기에서 자기 문서 포함 부모와 비교하여 단순히 부모가 약해진 효과를 구분한다. 새 비트 위치·더 넓은 조건·비용 완화는 동시에 바꾸지 않는다.

## 고정과 변경

고정은 B38 원문·innerFIT/SELECT/GROW/CAL/DEV 분할, 모든 source feature·8모델·1,190TRUE조건 등 등록수, 16출력Fork와 지원 pool, min512, theta=clip(G/(H+1),±1), max4계수, 모델당shortlist24, ROOT·CAL·전체 원문·문서·미노출 과거 어절 층 문턱이다. 출력 pool은 B38 원본을 그대로 쓰며 새 Credit 결과로 고르지 않는다.

innerFIT 안의 문서를 작성자별 id순으로 놓고 번갈아0/1 fold에 배정한다. 홀수 작성자 수는 고정 순서에서 양fold의 문서 수를 번갈아 맞춘다. 정확 fold 목록·문서/기호/활성 수를 코드 실행 전에 잠근다. GROW 재학습에도 같은 결정적 규칙을 쓴다. 두 fold 원문은 원래 승인된 FIT 안에만 있다. 유효 입력 관문은 양fold가 비어 있지 않고 모든 관측이 정확히 한 teacher에 배정되는 것이다. 기존 min512는 합친 원문 N에서 계산한다.

- OUT: 관측 문서의 반대 fold로 만든 부모에서 b를 읽어 G/H를 적립한다.
- IN: 같은 fold로 만든 부모에서 b를 읽는다. OUT과 같은 수의 부모·원문, 같은 source 후보·관측·실행 경로를 사용한다. fold의 기호 수/주소 지원 차이를 공개하여 완전히 같은 분포의 대조로 과장하지 않는다.

이 두 고정 protocol에서8모델을 각각 검사한다. 어느 protocol을 쓸지 DEV로 고르거나 두 family를 합쳐 후보를 추가하지 않는다. 각 protocol의 ROOT·후보 비용은 기존 실제 M/N/Q 그대로이고 기존 성공 문턱을 완화하지 않는다.

innerSELECT 예측 부모는 원래 전체 innerFIT RECENT, CAL/DEV 예측 부모는 원래 전체 GROW RECENT를 유지한다. 새 teacher는 계수 추정에만 쓴다. 따라서 학습 teacher와 추론 부모의 차이가 있으며 **교차 학습을 쓰면 반드시 좋아진다고 가정하지 않는다**. OUT/IN 선택을 각각 잠근 후 GROW의 같은 protocol으로 refit하고 기존 CAL 적용·노출 DEV 채점을 수행한다.

## 사전 검사와 판정

실행 전: 문서 제외 teacher가 현재 문서의 target count를 포함하지 않음, IN/OUT 배정/합산N 정확, 각 teacher의 한 문맥 출력 전체 공동확률 양수·정규화, original RECENT 완전 복원, 분리된 teacher에서 유효 합성 source 신호 및 NULL, 독립 Counter/string 구현 대조를 검사한다. target membership은 관측 후 학습 mask로만 쓰고 Read 때 정답 가지를 조건으로 삼지 않는다.

작동 통과와 자연 효능을 분리한다. OUT이 기존 B38와 matched IN에 대해 기존 원문 예측 문턱을 통과하고 문서·새 어절 층에서도 유지되는지 보고한다. 모든 후보 미선택이면 NO_GAIN_IN_SCOPE, 개선하되 원래 문턱/대조 미달이면 LIMITED_SIGNAL, 구현 불일치면 IMPLEMENTATION_MISMATCH다. RAW score·ROOT·CAL에서의 소거·실제 조건·문서별 손실·교차 teacher 비용을 따로 기록한다.

CPU main60초+독립 감사60초, 실패 포함 합계120초·512MiB·thread1. 2protocol×8모델·각24정밀쌍 상한을 사전 고정한다. 두fold teacher와 full parent의 변환/색인/배열/임시공간/peak를 포함한다. 구현·fold목록·코드·입력 hash를 잠그기 전에는 실행하지 않는다. 넘으면 종료·보존하며 사후 상한을 늘리지 않는다.

기존 B24의 관측 전 예측증거와 과거 OOF 부모 원리를 재사용한 일반 Credit 진단이다. GLIM 고유성·새 연산·Transformer 승리로 세지 않는다. 자연 양성이 나오더라도 현재 DEV는 노출 탐색 증거여서 ②완료에는 별도 미노출 문서·단어군 확인이 필요하다. ①100%,②83%,③~⑥0%·대기, 목표0% 유지.

실행 구체화: FOLDS/PREPARE를 학습 전에 고정. 준비 child도 누적120초에 포함하며 prepare10초/main60초/audit60초 각각과 합계120초 중 먼저 닿는 상한을 적용한다. INNER_SELECTION은 CAL/DEV 계산 전에 기록한다. teacher는 원문 빈도 부모이며 외부 pretrained/teacher는 없다.
