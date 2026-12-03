# B-5 잠긴 호출 확률의 판정 감사

2026-09-29. **실행 전 고정.** B-2/B-4의 10범주 진단은 관계 48건의 top-1 정답 0개를 호출 실패의 근거로 썼다. 그러나 STOP이 다수인 조건에서는 확률적으로 유익한 모델도 관계 top-1이 0일 수 있다. 이를 분리하기 위해 기존 B-2의 FIT 통계와 잠긴 EVAL 사건 **그대로** 3범주 호출 분포의 적절한 확률점수를 읽기 전용으로 재계산한다. 새 학습·후보 탐색·노브 변경·EVAL 조정은 없다. 노출 개발자료 감사이지 신선한 성능 검증이 아니다.

## LM 이득과 순차 경로

관계가 필요할 때 이를 확률로 구별하면 불필요한 관계 조회를 줄이고 출력 분포를 개선할 수 있다. 이는 `자연 관계 발견 → 인과적 호출 → 관계군·변형 선택 → GLIM 구조로 싸게 공유·실행 → 전체 LM` 중 두 번째 연결의 진단이다. 호출 정보가 있어도 GLIM 고유 이득은 별도이며, ②의 83%(5/6)와 ③~⑥ 0%·대기는 바꾸지 않는다.

## 입력·방법

- B-2 `ROUTER_MODEL.json`, `EVAL_EVENTS.json`, `RESULT.json`, `common.py`와 기본 목표의 sha256을 먼저 잠근다. 주층은 저장된 `strict_new_raw_root=true` 293사건, 관계48건, 문서17개와 정확히 같아야 한다.
- FIT의 `route_global`에 Laplace(1)를 적용한 `GLOBAL_ROUTE`와, B-2의 `route_table[gate]`를 강도8로 그 prior에 수축한 `GATE_ROUTE`를 비교한다. `gate`는 이미 B-2에 저장된 길이·동일 어절 앞선 횟수·종성 조건이다. STOP/REL/OTHER 확률 합은1이다.
- 전 사건의 3범주 평균 log loss(bit/사건), REL/non-REL 양성 확률의 binary log loss·Brier, ROC-AUC, 문서별 3범주 손실 승패, 실제 범주별 평균 예측확률과 평균 손실을 기록한다. ROC-AUC는 서로 다른 양성·음성 쌍에 0.5 동점점수를 준다. B-2 원래 TRUE의 정답 10범주 확률과 감사 재구축값의 일치도 확인한다.
- `CALL_INFORMATION_SIGNAL`은 GATE가 GLOBAL보다 **3범주 손실 ≥0.02 bit/사건** 낮고, REL AUC ≥0.55이며, 17문서 중 과반에서 3범주 총손실이 낮을 때만 통과한다. 미달이면 `NO_GAIN_IN_SCOPE` 또는 애매한 양성은 `INCONCLUSIVE`; top-1=0이라는 단일 이유로 `NO_GAIN`을 선언하지 않는다. GLIM 전용 판정은 이 감사에서 하지 않는다.

CPU 자식 전체≤120초, 개별≤60초, 최대 working/private/commit≤256MiB, 입력≤849사건·17문서 주층. 코드/자료 불일치 시 `IMPLEMENTATION_MISMATCH`로 중단. 봉인된 모델 재실행·GPU·외부 모델 없음. 노출 평가를 보고 새 route를 선택하거나 문턱을 바꾸지 않는다.
