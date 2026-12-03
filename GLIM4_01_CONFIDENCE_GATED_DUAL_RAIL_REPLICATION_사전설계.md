# GLIM4-01 confidence-gated dual-rail 독립 재현 사전설계

- 부모 알고리즘, confidence `0.5`(지지도 8회), 모델 용량, 학습 데이터, 가중치 격자와 모든 통과 문턱을 잠근다.
- 이전 판과 겹치지 않는 calibration `all_train[1,375,000:1,387,500]`, test `all_train[1,387,500:1,437,500]`만 사용한다.
- TRUE / SHUFFLE / TOKEN을 동일하게 다시 만든다.
- 통과 문턱: 총 개선 >= 0.40 BPC, exact 고유 >= 0.15, canonical fallback 고유 >= 0.05, 두 shuffle CI 양수, 두 대조군 마진 >= 0.10, overflow 0, finite.
- 결과를 본 뒤 수정하지 않는다. 실패하면 재현 실패로 봉인한다.

