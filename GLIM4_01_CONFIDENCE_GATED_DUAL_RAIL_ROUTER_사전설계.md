# GLIM4-01 confidence-gated dual-rail router 사전설계

- 바닥: 최근 64비트 GLIM 장부와 봉인된 canonical 주소 특징은 바꾸지 않는다.
- 새 알고리즘: 정확 경로 장부의 지지도가 `8`회 이상(`confidence >= 0.5`)이면 exact rail, 그보다 약하면 canonical GLIM 구조주소 rail만 실행한다. 두 rail은 서로의 학습 행을 먹지 않는다.
- 이유: 이전 dual-rail은 총 +0.4968 BPC였지만 한 readout 안에서 exact rail이 canonical rail을 대체해 canonical 고유 기여가 +0.0145에 그쳤다. 이번 판은 약한 정확기억을 구조 일반화로 넘기는 구조적 라우터다.
- 데이터: 장부 500K, rail 학습 500K, 예제 200K. calibration `all_train[1,312,500:1,325,000]`, test `all_train[1,325,000:1,375,000]`로 이전 판과 겹치지 않는다.
- 대조군: TRUE / 동일 빈도 SHUFFLE / TOKEN. 저장량, 조회량, 학습량, confidence 문턱, 가중치 격자를 동일하게 고정한다.
- 통과: TRUE 총 개선 >= 0.40 BPC, exact 고유 >= 0.15, canonical fallback 고유 >= 0.05, 양 rail shuffle 95% CI > 0, SHUFFLE/TOKEN 마진 각각 >= 0.10, trie overflow 0, finite.
- 금지: 임베딩, 토큰 ID 의미표, Transformer, 외부 모델/가중치/teacher, 결과를 본 뒤 문턱 변경.
- 실패 시: 이 파일의 판은 KILL로 봉인하고 같은 수치 튜닝을 반복하지 않는다.

