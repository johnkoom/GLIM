# 두 슬롯의 온라인 주변화: 행·열 변경만 방문하는 참조

PREPARED_NOT_RUN. 기존 확률 슬롯의 같은 forward 계산을 위한 범용 실행 참조다. 학습·자연자료·새 예측·비용 측정0. register 성능 실험을 재개하지 않는다.

원래 forward는 K개의 관측값과 EMPTY에 대해 joint matrix P의 모든 K² 상태를 방문한다. 한글 관측 y의 emission은 a + b1·I(r1=EMPTY) + c1·I(r1=y) + b2·I(r2=EMPTY) + c2·I(r2=y)다. a=λ0R(y), b1=λ1R(y), c1=λ1m, b2=λ2R(y), c2=λ2m. 따라서 posterior는 전역 배율 a/Q와 EMPTY/y의 두 행·두 열 변경으로 표현된다.

Write는 P_next = πKEEP·P_post + πSWAP·transpose(P_post) + πLOAD1·(delta_y outer column_marginal) + πLOAD2·(row_marginal outer delta_y)다. S=(P+Pᵀ)/2와 A=(P−Pᵀ)/2로 나누면 KEEP/SWAP은 S에 πKEEP+πSWAP, A에 πKEEP−πSWAP을 곱한다. LOAD는 y행·y열만 바꾼다. 대칭/반대칭의 행 합을 함께 보관해 필요한 주변확률을 조회한다.

lazy_forward.py는 각 전역 배율을 저장하고 수정하는 cell만 물리적으로 방문하는 Fraction 참조다. 대수적으로 단계당 O(K) cell 방문으로 같은 온라인 예측·갱신을 표현한다. 저장량은 O(K²) cell, 정확 유리수의 분자·분모 길이는 늘 수 있다. 배율0일 때 Python 객체 폐기 비용도 있다. 그러므로 O(K) 실제 실행시간·저장 bit·속도 우위라고 주장하지 않는다. 관측마다 bit 비용까지 측정해야 한다. backward/학습 비용은 이 소스로 해결하지 않았다.

조건: Read와 Write가 슬롯 상태에 직접 의존하지 않는 기존 controller일 때만 식이 성립한다. 상태 의존 controller를 추가하면 재도출해야 한다. is_han은 코덱이 주는 범주이며 역할 teacher가 아니다. 이 실행기는 코드 동일성만 사용하므로 자모·정수에서도 같은 알고리즘을 사용할 수 있다. GLIM 고유 이득은 아니다.

목표 연결: 정확 불확실성 상태 때문에 긴 자연 입력의 계산이 급증하는 병목을 조사할 수 있다. 자연 예측의 품질 문제를 이 실행 개선으로 대체하지 않는다. 필요 검산은 동일 유리수 dense 상태표와 온라인 모든 Q·전 상태·주변확률 대조이며 KEEP=SWAP, 빈 슬롯, 비한글, 재등장, 새 값, 방향 반전 경우를 포함해야 한다. 검산 실행 계약은 아직 없다. 소스 준비만으로 채택하지 않는다.

①100%(4/4),②83%(5/6),③~⑥0%·대기. 품질·구조·총비용 성과 없음.
